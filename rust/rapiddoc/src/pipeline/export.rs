//! Finish the public document in Rust before crossing a language boundary.
use super::*;

impl Output {
    pub fn render_document(
        &mut self,
        make_mode: &str,
        image_path_prefix: &str,
        magika_runtime: Option<&Path>,
    ) -> Result<(), Error> {
        crate::legacy_page::with_host_page_budget(|| {
            self.render_document_inner(make_mode, image_path_prefix, magika_runtime)
        })
    }

    fn render_document_inner(
        &mut self,
        make_mode: &str,
        image_path_prefix: &str,
        magika_runtime: Option<&Path>,
    ) -> Result<(), Error> {
        let (markdown, content) = crate::document_output::render(
            &mut self.metadata["pages"], make_mode, image_path_prefix, magika_runtime,
        )?;
        self.metadata["markdown"] = markdown;
        self.metadata["content_list_json"] = content;
        Ok(())
    }
}
