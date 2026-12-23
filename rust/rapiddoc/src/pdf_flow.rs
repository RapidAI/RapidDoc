//! Page-local control flow. The executor owns all pixels, lines and model sessions.
//! Scoped executors own a flow for the lifetime of one page.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Layout,
    NativeText,
    Ocr,
    RecoveryCrops,
}

/// Each task occurs at most once per page. Backend retries keep the same request.
/// A new parse (including a restart) needs a fresh document ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub document: u64,
    pub page: usize,
    pub task: Task,
}

/// Initial classification from the Rust PDF source, independent of the model backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Native,
    Ocr,
}

impl Route {
    pub fn from_method(method: Option<&str>) -> Self {
        if method == Some("txt") {
            Self::Native
        } else {
            Self::Ocr
        }
    }

    pub fn text_task(self) -> Task {
        match self {
            Self::Native => Task::NativeText,
            Self::Ocr => Task::Ocr,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    Native,
    Regions,
    FullPage,
    WithRecoveryCrops,
}

/// Only facts needed for scheduling cross the executor boundary.
pub enum Output {
    Layout(Route),
    NativeText { needs_ocr: bool },
    Ocr { full_page: bool },
    RecoveryCrops,
    Failed,
}

pub enum Recovery {
    Complete,
    NeedCrops,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Run(Request),
    Ready,
    Failed,
    Cancelled,
}

pub struct PageFlow(Step);

impl PageFlow {
    pub fn new(document: u64, page: usize) -> Self {
        Self(Step::Run(Request {
            document,
            page,
            task: Task::Layout,
        }))
    }

    pub fn step(&self) -> Step {
        self.0
    }

    /// The result cannot cross documents here: the flow is owned by the
    /// native page or the single async parse_page invocation, never a queue.
    pub fn after_layout(page: usize, route: Route) -> Self {
        let mut flow = Self::new(0, page);
        flow.submit(Output::Layout(route), |_| unreachable!());
        flow
    }

    pub fn pending(&self) -> Option<Task> {
        match self.0 {
            Step::Run(request) => Some(request.task),
            _ => None,
        }
    }

    pub fn submit(&mut self, output: Output, check: impl FnOnce(Evidence) -> Recovery) {
        if let Step::Run(request) = self.0 {
            if self.accept(request, output, check) {
                return;
            }
        }
        self.0 = Step::Failed;
    }

    pub fn missing_text(&mut self) {
        self.submit(Output::NativeText { needs_ocr: true }, |_| unreachable!());
    }

    /// Both executors pass this gate before publishing a page.
    pub fn finish_text(&mut self, full_page: bool, check: impl FnOnce(Evidence) -> Recovery) {
        let output = match self.pending() {
            Some(Task::NativeText) => Output::NativeText { needs_ocr: false },
            Some(Task::Ocr) => Output::Ocr { full_page },
            Some(Task::RecoveryCrops) => Output::RecoveryCrops,
            _ => Output::Failed,
        };
        self.submit(output, check);
    }

    /// Recovery is synchronous. Only missing crops introduce another wait.
    /// Stale results never invoke the callback or change the current request.
    #[must_use = "discard the associated result buffers when the request is rejected"]
    pub fn accept(
        &mut self,
        request: Request,
        output: Output,
        check: impl FnOnce(Evidence) -> Recovery,
    ) -> bool {
        if self.0 != Step::Run(request) {
            return false;
        }
        let run = |task| Step::Run(Request { task, ..request });
        let recover = |evidence| match check(evidence) {
            Recovery::Complete => Step::Ready,
            Recovery::NeedCrops if matches!(evidence, Evidence::Native | Evidence::Regions) => {
                run(Task::RecoveryCrops)
            }
            // The requested evidence is already present. Never loop on it.
            Recovery::NeedCrops | Recovery::Failed => Step::Failed,
        };
        self.0 = match (request.task, output) {
            (Task::Layout, Output::Layout(route)) => run(route.text_task()),
            (Task::NativeText, Output::NativeText { needs_ocr: true }) => run(Task::Ocr),
            (Task::NativeText, Output::NativeText { needs_ocr: false }) => {
                recover(Evidence::Native)
            }
            (Task::Ocr, Output::Ocr { full_page }) => recover(if full_page {
                Evidence::FullPage
            } else {
                Evidence::Regions
            }),
            (Task::RecoveryCrops, Output::RecoveryCrops) => recover(Evidence::WithRecoveryCrops),
            (_, Output::Failed) => Step::Failed,
            _ => return false,
        };
        true
    }

    pub fn cancel(&mut self) {
        if matches!(self.0, Step::Run(_)) {
            self.0 = Step::Cancelled;
        }
    }
}
