// Copyright (c) 2026 TPT Solutions
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Verifies the Phase 1 milestone: cropping allocates nothing.
//!
//! A counting global allocator tracks every allocation. This file holds a
//! single test, so the counter is not disturbed by parallel tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use tpt_ocr::OcrImage;

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn cropping_allocates_nothing_and_shares_memory() {
    let (w, h, ch) = (640usize, 480usize, 3usize);
    let data: Vec<u8> = (0..w * h * ch).map(|i| (i % 251) as u8).collect();
    // Build the view before measuring, so only the crops are counted.
    let image = OcrImage::new(&data, w, h, w * ch, ch as u8).unwrap();

    let before = ALLOCATIONS.load(Ordering::SeqCst);
    let mut checksum = 0usize;
    for i in 0..1000 {
        let x = (i * 7) % (w - 64);
        let y = (i * 13) % (h - 64);
        let crop = image.sub_image(x, y, 64, 64).unwrap();
        // Read through the view so the optimiser cannot drop the work.
        checksum = checksum.wrapping_add(crop.row(63).unwrap()[0] as usize);
        checksum = checksum.wrapping_add(crop.pixel(0, 0).unwrap()[1] as usize);
    }
    let after = ALLOCATIONS.load(Ordering::SeqCst);

    assert!(checksum > 0);
    assert_eq!(after - before, 0, "sub_image allocated during cropping");

    // The crop borrows the parent buffer rather than copying it.
    let crop = image.sub_image(4, 4, 8, 8).unwrap();
    assert_eq!(crop.row(0).unwrap().as_ptr(), image.row(4).unwrap()[4 * ch..].as_ptr());
    assert_eq!(crop.stride(), w * ch);
}
