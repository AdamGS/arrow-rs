// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Criterion benchmark measuring throughput of PLAIN-encoded `Utf8View` reads
//! across dense and sparse `RowSelection` patterns.

use std::hint;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringViewArray};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{
    ParquetRecordBatchReaderBuilder, RowSelection, RowSelectionPolicy, RowSelector,
};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const CONST_ROWS: usize = 4_000_000;
const CONST_ROW_GROUP_ROWS: usize = 1_000_000;
const CONST_STRING_LEN: usize = 60;

const RANDOM_ROWS: usize = 1_000_000;
const RANDOM_ROW_GROUP_ROWS: usize = 500_000;

const BATCH_SIZE: usize = 8192;
const SMALL_BATCH_SIZE: usize = 100;

fn periodic_selection(total_rows: usize, select: usize, stride: usize) -> RowSelection {
    let mut selectors = Vec::new();
    let mut pos = 0;
    while pos < total_rows {
        let take = select.min(total_rows - pos);
        selectors.push(RowSelector::select(take));
        pos += take;
        if pos < total_rows {
            let skip = (stride - select).min(total_rows - pos);
            selectors.push(RowSelector::skip(skip));
            pos += skip;
        }
    }
    RowSelection::from(selectors)
}

fn write_const_plain_utf8_view() -> Bytes {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Utf8View,
        false,
    )]));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_max_row_group_row_count(Some(CONST_ROW_GROUP_ROWS))
        .build();

    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, schema.clone(), Some(props)).unwrap();
    let chunk_rows = 100_000;
    let pad = "x".repeat(CONST_STRING_LEN - 13);
    for chunk_idx in 0..(CONST_ROWS / chunk_rows) {
        let base = chunk_idx * chunk_rows;
        let arr = StringViewArray::from_iter_values(
            (0..chunk_rows).map(|i| format!("row_{:08}_{pad}", base + i)),
        );
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(arr) as ArrayRef]).unwrap();
        writer.write(&batch).unwrap();
    }
    writer.close().unwrap();
    Bytes::from(out)
}

fn write_random_nullable_plain_utf8_view() -> Bytes {
    let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8View, true)]));
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_compression(Compression::UNCOMPRESSED)
        .set_max_row_group_row_count(Some(RANDOM_ROW_GROUP_ROWS))
        .build();

    let mut rng = StdRng::seed_from_u64(0x5EA1_B17E);
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, schema.clone(), Some(props)).unwrap();
    let chunk_rows = 100_000;
    let payload = "abcdefghijklmnopqrstuvwxyz0123456789".repeat(4);
    for _ in 0..(RANDOM_ROWS / chunk_rows) {
        let arr: StringViewArray = (0..chunk_rows)
            .map(|_| {
                if rng.random_range(0..5u8) == 0 {
                    None
                } else {
                    let len = rng.random_range(0..=120usize);
                    let start = rng.random_range(0..20usize);
                    Some(&payload[start..start + len])
                }
            })
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(arr) as ArrayRef]).unwrap();
        writer.write(&batch).unwrap();
    }
    writer.close().unwrap();
    Bytes::from(out)
}

fn read_all(
    parquet_bytes: &Bytes,
    batch_size: usize,
    selection: Option<&RowSelection>,
    policy: RowSelectionPolicy,
) -> usize {
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(parquet_bytes.clone())
        .unwrap()
        .with_batch_size(batch_size)
        .with_row_selection_policy(policy);
    if let Some(sel) = selection {
        builder = builder.with_row_selection(sel.clone());
    }
    let reader = builder.build().unwrap();
    let mut rows = 0;
    for batch in reader {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        hint::black_box(batch);
    }
    rows
}

fn bench_dataset(c: &mut Criterion, group_name: &str, parquet_bytes: &Bytes, total_rows: usize) {
    let cases: Vec<(&str, usize, Option<RowSelection>)> = vec![
        ("all_bs8192", BATCH_SIZE, None),
        ("all_bs100", SMALL_BATCH_SIZE, None),
        (
            "500_of_1000",
            BATCH_SIZE,
            Some(periodic_selection(total_rows, 500, 1_000)),
        ),
        (
            "9000_of_40000",
            BATCH_SIZE,
            Some(periodic_selection(total_rows, 9_000, 40_000)),
        ),
        (
            "1_of_100",
            BATCH_SIZE,
            Some(periodic_selection(total_rows, 1, 100)),
        ),
        (
            "1_of_1000",
            BATCH_SIZE,
            Some(periodic_selection(total_rows, 1, 1_000)),
        ),
        (
            "50_of_20000",
            BATCH_SIZE,
            Some(periodic_selection(total_rows, 50, 20_000)),
        ),
    ];

    let mut group = c.benchmark_group(group_name);
    group.sample_size(10);
    for (name, batch_size, selection) in &cases {
        group.bench_with_input(BenchmarkId::from_parameter(name), name, |b, _| {
            b.iter(|| {
                let rows = read_all(
                    parquet_bytes,
                    *batch_size,
                    selection.as_ref(),
                    RowSelectionPolicy::Selectors,
                );
                hint::black_box(rows);
            });
        });
    }
    group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    let const_bytes = write_const_plain_utf8_view();
    bench_dataset(c, "byte_view_sparse/const_60B", &const_bytes, CONST_ROWS);

    let random_bytes = write_random_nullable_plain_utf8_view();
    bench_dataset(
        c,
        "byte_view_sparse/random_nullable",
        &random_bytes,
        RANDOM_ROWS,
    );
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
