// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::arrow::buffer::bit_util::count_set_bits;
use crate::arrow::record_reader::buffer::ValuesBuffer;
use crate::errors::{ParquetError, Result};
use arrow_array::{ArrayRef, BinaryViewArray, StringViewArray};
use arrow_buffer::{Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::DataType as ArrowType;
use std::sync::Arc;

/// A buffer of view type byte arrays that can be converted into
/// `GenericByteViewArray`
///
/// Note this does not reuse `GenericByteViewBuilder` due to the need to call `pad_nulls`
/// and reuse the existing logic for Vec in the parquet crate
#[derive(Debug, Default)]
pub struct ViewBuffer {
    pub views: Vec<u128>,
    pub buffers: Vec<Buffer>,
}

impl ViewBuffer {
    /// Create a new ViewBuffer with capacity for the specified number of views
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            views: Vec::with_capacity(capacity),
            buffers: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    pub fn append_block(&mut self, block: Buffer) -> u32 {
        let block_id = self.buffers.len() as u32;
        self.buffers.push(block);
        block_id
    }

    /// Converts this into an [`ArrayRef`] with the provided `data_type` and `null_buffer`
    pub fn into_array(self, null_buffer: Option<Buffer>, data_type: &ArrowType) -> ArrayRef {
        let len = self.views.len();
        let views = ScalarBuffer::from(self.views);
        let nulls = null_buffer.and_then(|b| NullBuffer::from_unsliced_buffer(b, len));
        let buffers = self.buffers.into();
        match data_type {
            ArrowType::Utf8View => {
                // Safety: views were created correctly, and checked that the data is utf8 when building the buffer
                unsafe { Arc::new(StringViewArray::new_unchecked(views, buffers, nulls)) }
            }
            ArrowType::BinaryView => {
                // Safety: views were created correctly
                unsafe { Arc::new(BinaryViewArray::new_unchecked(views, buffers, nulls)) }
            }
            _ => panic!("Unsupported data type: {data_type}"),
        }
    }
}

// Keep error allocation out of `pad_nulls` so `Vec::resize` keeps inlining its zeroing fast path.
#[cold]
fn pad_nulls_err(msg: &'static str) -> ParquetError {
    ParquetError::General(msg.to_owned())
}

fn scatter_overlap_word(
    views: &mut [u128],
    base: usize,
    mut word: u16,
    read_offset: usize,
    mut src: usize,
) -> usize {
    while word != 0 && src > read_offset {
        let bit = 15 - word.leading_zeros() as usize;
        word ^= 1 << bit;
        src -= 1;
        let dst = base + bit;
        if dst == src {
            return read_offset;
        }
        // Zero vacated null slots so array validation and downstream scans never see stale views.
        views[dst] = std::mem::take(&mut views[src]);
    }
    src
}

impl ValuesBuffer for ViewBuffer {
    fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity(capacity)
    }

    fn reserve_exact(&mut self, additional: usize) {
        self.views.reserve_exact(additional);
    }

    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()> {
        let (Some(expected_len), Some(new_len)) = (
            read_offset.checked_add(values_read),
            read_offset.checked_add(levels_read),
        ) else {
            return Err(pad_nulls_err("overflow padding nulls in view buffer"));
        };
        if self.views.len() != expected_len || values_read > levels_read {
            return Err(pad_nulls_err(
                "found corrupt level data while padding nulls",
            ));
        }
        if values_read == levels_read {
            return Ok(());
        }
        let required_bytes = new_len.div_ceil(8);
        if valid_mask.len() < required_bytes
            || count_set_bits(valid_mask, read_offset..new_len) != values_read
        {
            return Err(pad_nulls_err(
                "found corrupt level data while padding nulls",
            ));
        }

        self.views.resize(new_len, 0);
        if values_read == 0 {
            return Ok(());
        }

        let views = self.views.as_mut_slice();
        let mut value_pos = expected_len;
        let full_words = new_len / 16;
        let (full_bytes, tail_bytes) = valid_mask[..required_bytes].split_at(full_words * 2);

        let tail_mask = (1u16 << (new_len % 16)) - 1;
        let tail_word = match tail_bytes {
            [a] => *a as u16,
            [a, b] => u16::from_le_bytes([*a, *b]),
            _ => 0,
        } & tail_mask;
        if tail_word != 0 {
            value_pos =
                scatter_overlap_word(views, full_words * 16, tail_word, read_offset, value_pos);
        }

        // Disjoint phase: `value_pos <= base`, so each 16-view destination chunk is disjoint from
        // `views[..value_pos]` and scatters forward without bounds checks.
        let (chunks, _) = full_bytes.as_chunks::<2>();
        let mut word_idx = chunks.len();
        while word_idx > 0 && value_pos > read_offset {
            let base = (word_idx - 1) * 16;
            if value_pos > base {
                break;
            }
            let mut word = u16::from_le_bytes(chunks[word_idx - 1]) as u32;
            if word == 0 {
                word_idx -= 1;
                continue;
            }
            let count = word.count_ones() as usize;
            let Some(new_pos) = value_pos.checked_sub(count) else {
                break;
            };
            word_idx -= 1;
            let (head, dst) = views[..base + 16].split_last_chunk_mut::<16>().unwrap();
            if word == u16::MAX as u32 {
                let src = &mut head[new_pos..value_pos];
                dst.copy_from_slice(src);
                src.fill(0);
            } else {
                for s in &mut head[new_pos..value_pos] {
                    let bit = (word.trailing_zeros() as usize) & 15;
                    word &= word - 1;
                    // Zero vacated null slots so array validation and downstream scans never see stale views.
                    dst[bit] = std::mem::take(s);
                }
            }
            value_pos = new_pos;
        }

        // Overlap phase: source and destination may overlap, so walk right-to-left until `dst == src`.
        for (i, &chunk) in chunks[..word_idx].iter().enumerate().rev() {
            if value_pos == read_offset {
                break;
            }
            value_pos = scatter_overlap_word(
                views,
                i * 16,
                u16::from_le_bytes(chunk),
                read_offset,
                value_pos,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    use arrow::array::make_view;
    use arrow_array::Array;
    use arrow_array::cast::AsArray;

    use super::*;

    #[test]
    fn test_view_buffer_empty() {
        let buffer = ViewBuffer::with_capacity(0);
        let array = buffer.into_array(None, &ArrowType::Utf8View);
        let strings = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();
        assert_eq!(strings.len(), 0);
    }

    #[test]
    fn test_view_buffer_append_view() {
        let mut buffer = ViewBuffer::with_capacity(0);
        let data = b"0123456789long string to test string view";
        let string_buffer = Buffer::from(data);
        let block_id = buffer.append_block(string_buffer);

        buffer.views.push(make_view(&data[0..1], block_id, 0));
        buffer.views.push(make_view(&data[1..10], block_id, 1));
        buffer.views.push(make_view(&data[10..41], block_id, 10));

        let array = buffer.into_array(None, &ArrowType::Utf8View);
        let string_array = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();
        assert_eq!(
            string_array.iter().collect::<Vec<_>>(),
            vec![
                Some("0"),
                Some("123456789"),
                Some("long string to test string view"),
            ]
        );
    }

    #[test]
    fn test_view_buffer_pad_null() {
        let mut buffer = ViewBuffer::with_capacity(0);
        let data = b"0123456789long string to test string view";
        let string_buffer = Buffer::from(data);
        let block_id = buffer.append_block(string_buffer);

        buffer.views.push(make_view(&data[0..1], block_id, 0));
        buffer.views.push(make_view(&data[1..10], block_id, 1));
        buffer.views.push(make_view(&data[10..41], block_id, 10));

        let valid = [true, false, false, true, false, false, true];
        let valid_mask = Buffer::from_iter(valid.iter().copied());

        buffer
            .pad_nulls(1, 2, valid.len() - 1, valid_mask.as_slice())
            .unwrap();

        let array = buffer.into_array(Some(valid_mask), &ArrowType::Utf8View);
        let strings = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();

        assert_eq!(
            strings.iter().collect::<Vec<_>>(),
            vec![
                Some("0"),
                None,
                None,
                Some("123456789"),
                None,
                None,
                Some("long string to test string view"),
            ]
        );
    }

    #[test]
    fn test_view_buffer_pad_nulls_zeroes_slots() {
        let cases: Vec<(usize, Vec<bool>)> = vec![
            (0, (0..15).map(|i| i % 3 == 1).collect()),
            (1, (0..8).map(|i| i % 3 == 1).collect()),
            (5, vec![false; 20]),
            (
                16,
                // Leading in-place valid bits (`dst == src`), all-null word (`0`), mixed, all-valid (`u16::MAX`).
                (0..80)
                    .map(|i| i < 4 || (32..48).contains(&i) && i % 2 == 0 || i >= 48)
                    .collect(),
            ),
            (13, (0..150).map(|i| i % 3 == 1 && i != 149).collect()),
            (67, (0..150).map(|i| i % 3 == 1 && i != 149).collect()),
        ];
        for (read_offset, tail_valid) in cases {
            let levels_read = tail_valid.len();
            let mut valid = vec![true; read_offset];
            valid.extend(tail_valid);
            let values_read = valid[read_offset..].iter().filter(|&&v| v).count();

            let mut raw = vec![b'x'; 20_000];
            let vals: Vec<String> = (0..values_read)
                .map(|i| format!("long-padded-val-{read_offset:02}-{i:03}"))
                .collect();
            let mut buffer = ViewBuffer::with_capacity(read_offset + levels_read);
            buffer
                .views
                .extend((0..read_offset).map(|i| make_view(format!("p{i:02}").as_bytes(), 0, 0)));
            for (i, s) in vals.iter().enumerate() {
                raw[i * 200..i * 200 + s.len()].copy_from_slice(s.as_bytes());
            }
            let block_id = buffer.append_block(Buffer::from_vec(raw));
            buffer.views.extend(
                vals.iter()
                    .enumerate()
                    .map(|(i, s)| make_view(s.as_bytes(), block_id, (i * 200) as u32)),
            );

            let valid_mask = Buffer::from_iter(valid.iter().copied());
            buffer
                .pad_nulls(read_offset, values_read, levels_read, valid_mask.as_slice())
                .unwrap();
            assert!(
                valid
                    .iter()
                    .enumerate()
                    .all(|(i, &ok)| ok || buffer.views[i] == 0)
            );

            let array = buffer.into_array(Some(valid_mask), &ArrowType::Utf8View);
            array.to_data().validate_full().unwrap();
            let strings = array.as_string_view();

            let mut iter = vals.into_iter();
            let expected: StringViewArray = valid
                .iter()
                .enumerate()
                .map(|(i, &ok)| {
                    (i < read_offset)
                        .then(|| format!("p{i:02}"))
                        .or_else(|| ok.then(|| iter.next().unwrap()))
                })
                .collect();
            assert_eq!(strings, &expected);
        }
    }

    #[test]
    fn test_view_buffer_pad_nulls_corrupt_inputs() {
        for (name, initial, read_offset, values_read, levels_read, mask) in [
            ("views len", 1, 0, 2, 3, [0b001u8].as_slice()),
            ("values > levels", 3, 0, 3, 2, &[0b111]),
            ("short mask", 1, 0, 1, 9, &[0b1]),
            ("too few bits", 2, 0, 2, 4, &[0b0001]),
            ("too many bits", 1, 0, 1, 4, &[0b0111]),
            ("offset+vals overflow", 0, usize::MAX, 1, 1, &[0]),
            ("offset+lvls overflow", 0, usize::MAX, 0, 1, &[0]),
        ] {
            let mut b = ViewBuffer::with_capacity(initial);
            b.views
                .extend((0..initial).map(|i| make_view(format!("v{i}").as_bytes(), 0, 0)));
            let snap = b.views.clone();
            assert!(
                b.pad_nulls(read_offset, values_read, levels_read, mask)
                    .is_err(),
                "{name}"
            );
            assert_eq!(b.views, snap, "{name}");
        }

        // Bits and bytes past `read_offset + levels_read` are ignored safely.
        for (values_read, levels_read, mask) in [
            (2usize, 4usize, [0b1111_0101u8].as_slice()),
            (0, 4, &[0b1111_0000]),
            (2, 11, &[0b0000_0001, 0b1111_1100, 0xff]),
            (1, 16, &[0b0000_0001, 0b0000_0000, 0xff]),
        ] {
            let mut b = ViewBuffer::with_capacity(levels_read);
            b.views
                .extend((0..values_read).map(|i| make_view(format!("v{i}").as_bytes(), 0, 0)));
            b.pad_nulls(0, values_read, levels_read, mask).unwrap();
            assert_eq!(b.views.len(), levels_read);
            let array = b.into_array(Some(Buffer::from(mask)), &ArrowType::Utf8View);
            array.to_data().validate_full().unwrap();
            let mut next = 0usize;
            let expected: Vec<Option<String>> = (0..levels_read)
                .map(|i| {
                    ((mask[i / 8] >> (i % 8)) & 1 != 0).then(|| {
                        let s = format!("v{next}");
                        next += 1;
                        s
                    })
                })
                .collect();
            assert_eq!(
                array
                    .as_string_view()
                    .iter()
                    .map(|v| v.map(str::to_owned))
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}
