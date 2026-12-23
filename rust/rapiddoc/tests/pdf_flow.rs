// Replay production transitions without exporting the internal Rust API.
#[path = "../src/pdf_flow.rs"]
mod pdf_flow;
use pdf_flow::*;

fn pending(flow: &PageFlow, expected: Task) -> Request {
    let Step::Run(request) = flow.step() else {
        panic!("no pending task")
    };
    assert_eq!(request.task, expected);
    request
}

fn layout(flow: &mut PageFlow, route: Route) {
    let request = pending(flow, Task::Layout);
    assert!(flow.accept(request, Output::Layout(route), |_| unreachable!()));
}

#[cfg_attr(test, test)]
fn production_text_routes() {
    for method in [Some("txt"), Some("ocr"), None] {
        for full_page in [false, true] {
            let mut page = PageFlow::after_layout(3, Route::from_method(method));
            if method == Some("txt") {
                assert_eq!(page.pending(), Some(Task::NativeText));
                page.missing_text();
            }
            assert_eq!(page.pending(), Some(Task::Ocr));
            page.finish_text(full_page, |evidence| match evidence {
                Evidence::FullPage => Recovery::Complete,
                Evidence::Regions => Recovery::NeedCrops,
                _ => unreachable!(),
            });
            if !full_page {
                assert_eq!(page.pending(), Some(Task::RecoveryCrops));
                page.finish_text(false, |evidence| {
                    assert_eq!(evidence, Evidence::WithRecoveryCrops);
                    Recovery::Complete
                });
            }
            assert_eq!(page.step(), Step::Ready);
        }
    }
}

#[cfg_attr(test, test)]
fn mixed_tail_batch() {
    let mut pages = [
        PageFlow::new(7, 4),
        PageFlow::new(7, 5),
        PageFlow::new(7, 6),
    ];
    layout(&mut pages[0], Route::Native);
    layout(&mut pages[1], Route::Ocr);
    layout(&mut pages[2], Route::Native);
    let native = pending(&pages[0], Task::NativeText);
    let fallback = pending(&pages[2], Task::NativeText);
    assert!(pages[2].accept(
        fallback,
        Output::NativeText { needs_ocr: true },
        |_| unreachable!()
    ));
    assert!(
        pages[0].accept(native, Output::NativeText { needs_ocr: false }, |e| {
            assert_eq!(e, Evidence::Native);
            Recovery::Complete
        })
    );

    // The final two OCR requests do not fill a four-page batch.
    let batch: Vec<_> = pages
        .iter()
        .filter_map(|page| match page.step() {
            Step::Run(request) if request.task == Task::Ocr => Some(request),
            _ => None,
        })
        .collect();
    assert_eq!(batch.len(), 2);
    assert!(!pages[1].accept(batch[1], Output::Failed, |_| unreachable!()));
    for chunk in batch.chunks(4) {
        for &request in chunk.iter().rev() {
            let page = &mut pages[request.page - 4];
            assert!(page.accept(request, Output::Ocr { full_page: true }, |e| {
                assert_eq!(e, Evidence::FullPage);
                Recovery::Complete
            }));
            assert!(!page.accept(request, Output::Failed, |_| unreachable!()));
        }
    }
    assert!(pages.iter().all(|p| p.step() == Step::Ready));
}

#[cfg_attr(test, test)]
fn recovery_is_bounded() {
    let mut text = PageFlow::new(1, 3);
    layout(&mut text, Route::Native);
    let native = pending(&text, Task::NativeText);
    assert!(
        text.accept(native, Output::NativeText { needs_ocr: false }, |_| {
            Recovery::NeedCrops
        })
    );
    let crops = pending(&text, Task::RecoveryCrops);
    text.cancel();
    assert!(!text.accept(crops, Output::RecoveryCrops, |_| unreachable!()));

    let mut scan = PageFlow::new(1, 4);
    layout(&mut scan, Route::Ocr);
    let ocr = pending(&scan, Task::Ocr);
    assert!(scan.accept(ocr, Output::Ocr { full_page: true }, |_| {
        Recovery::NeedCrops
    }));
    assert_eq!(scan.step(), Step::Failed);

    for complete in [true, false] {
        let mut page = PageFlow::new(1, 0);
        layout(&mut page, Route::Ocr);
        let ocr = pending(&page, Task::Ocr);
        assert!(page.accept(ocr, Output::Ocr { full_page: false }, |e| {
            assert_eq!(e, Evidence::Regions);
            Recovery::NeedCrops
        }));
        let crops = pending(&page, Task::RecoveryCrops);
        assert!(!page.accept(ocr, Output::Failed, |_| unreachable!()));
        assert!(page.accept(crops, Output::RecoveryCrops, |e| {
            assert_eq!(e, Evidence::WithRecoveryCrops);
            if complete {
                Recovery::Complete
            } else {
                Recovery::NeedCrops
            }
        }));
        assert_eq!(
            page.step(),
            if complete { Step::Ready } else { Step::Failed }
        );
    }
}

#[cfg_attr(test, test)]
fn cancellation_and_failure() {
    let mut old = PageFlow::new(1, 2);
    let stale = pending(&old, Task::Layout);
    old.cancel();
    assert!(!old.accept(stale, Output::Failed, |_| unreachable!()));
    assert_eq!(old.step(), Step::Cancelled);
    let mut page = PageFlow::new(2, 2);
    assert!(!page.accept(stale, Output::Failed, |_| unreachable!()));
    let request = pending(&page, Task::Layout);
    assert!(!page.accept(request, Output::RecoveryCrops, |_| unreachable!()));
    assert!(page.accept(request, Output::Failed, |_| unreachable!()));
    page.cancel();
    assert_eq!(page.step(), Step::Failed);
    assert!(!page.accept(request, Output::Layout(Route::Native), |_| unreachable!()));

    let mut page = PageFlow::new(3, 2);
    layout(&mut page, Route::Ocr);
    let request = pending(&page, Task::Ocr);
    assert!(page.accept(request, Output::Ocr { full_page: true }, |_| {
        Recovery::Failed
    }));
    assert_eq!(page.step(), Step::Failed);
}

#[cfg_attr(test, test)]
fn backend_retry_is_one_logical_request() {
    let mut page = PageFlow::new(4, 1);
    layout(&mut page, Route::Ocr);
    let request = pending(&page, Task::Ocr);
    let mut attempts = 0;
    let mut infer = || {
        attempts += 1;
        if attempts == 1 {
            Err(())
        } else {
            Ok(Output::Ocr { full_page: true })
        }
    };
    let output = infer().or_else(|_| infer()).unwrap();
    assert_eq!(attempts, 2);
    assert!(page.accept(request, output, |_| Recovery::Complete));
    assert!(!page.accept(request, Output::Failed, |_| unreachable!()));
    assert_eq!(page.step(), Step::Ready);
}

#[cfg(all(target_arch = "wasm32", not(test)))]
mod browser {
    use super::*;
    use std::cell::RefCell;

    #[no_mangle]
    pub extern "C" fn replay() {
        production_text_routes();
        mixed_tail_batch();
        recovery_is_bounded();
        cancellation_and_failure();
        backend_retry_is_one_logical_request();
    }

    // Test-only bridge for JS promises resolving after the next document starts.
    thread_local! {
        static PAGE: RefCell<PageFlow> = RefCell::new(PageFlow::new(0, 0));
    }

    #[no_mangle]
    pub extern "C" fn begin(document: u32) {
        PAGE.with_borrow_mut(|page| {
            page.cancel();
            *page = PageFlow::new(document.into(), 0);
            layout(page, Route::Ocr);
        });
    }

    #[no_mangle]
    pub extern "C" fn deliver(document: u32) -> bool {
        PAGE.with_borrow_mut(|page| {
            let request = Request {
                document: document.into(),
                page: 0,
                task: Task::Ocr,
            };
            page.accept(request, Output::Ocr { full_page: true }, |_| {
                Recovery::Complete
            })
        })
    }
}
