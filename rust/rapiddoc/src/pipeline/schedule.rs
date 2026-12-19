use super::*;
use std::sync::mpsc;

impl Engine {
    pub(super) fn detect_page(
        &mut self,
        page: &mut Page,
        r: &Request,
        resolve: &mut Resolver<'_>,
        timings: &mut Timings,
        memory: &mut RecognitionMemory,
    ) -> Result<(), Error> {
        let started = std::time::Instant::now();
        let loading = self.models.initialization_time();
        self.prepare_ocr(page, r, resolve, timings, memory)?;
        timings.phase(
            "ocr_detection_and_crops",
            started,
            self.models.initialization_time() - loading,
            array(&page.plan["detect"])?.len(),
        );
        Ok(())
    }
}

// Only references into the existing page window cross threads. Keep lazy
// resolution on the caller thread, including when no page needs detection.
pub(super) fn overlap(
    mut worker: Engine,
    pages: &mut [Page],
    window: usize,
    r: &Request,
    resolve: &mut Resolver<'_>,
    mut prepare: impl FnMut(&mut [Page], &mut Resolver<'_>) -> Result<(), Error>,
) -> Result<Timings, Error> {
    let groups = pages.chunks_mut(window);
    let limits = crate::legacy_page::budget::host_resources();
    std::thread::scope(|scope| {
        let (send, groups_rx) = mpsc::channel::<&mut [Page]>();
        type Lookup = (String, mpsc::Sender<Result<Descriptor, Error>>);
        let (lookup, requests) = mpsc::channel::<Lookup>();
        let detect = move || -> Result<Timings, Error> {
            let mut timings = Timings::default();
            let mut memory = RecognitionMemory::default();
            let mut find = |role: &str| {
                let (tx, rx) = mpsc::channel();
                lookup.send((role.into(), tx)).map_err(error)?;
                rx.recv().map_err(error)?
            };
            for group in groups_rx {
                for page in group {
                    worker.detect_page(page, r, &mut find, &mut timings, &mut memory)?;
                }
            }
            timings.0.insert(
                "model_initialization",
                (worker.models.initialization_time(), 1),
            );
            Ok(timings)
        };
        let job = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                crate::legacy_page::with_host_resources(limits, || {
                    crate::legacy_page::with_host_page_budget(|| {
                        rapiddoc_inference::crop::with_sampling(r.crop_sampling, detect)
                    })
                })
            })
            .map_err(error)?;
        let result = (|| {
            for group in groups {
                prepare(group, resolve)?;
                for (role, reply) in requests.try_iter() {
                    let _ = reply.send(resolve(&role));
                }
                if send.send(group).is_err() {
                    break;
                }
            }
            Ok::<_, Error>(())
        })();
        drop(send);
        if result.is_ok() {
            for (role, reply) in requests.iter() {
                let _ = reply.send(resolve(&role));
            }
        }
        drop(requests);
        let detected = job
            .join()
            .map_err(|_| error("OCR detection worker panicked"))?;
        result?;
        detected
    })
}
