// DocVortex takes a table of local function pointers. Only opaque PDFium
// handles cross the ABI; pdfium-render copies each output into Rust memory.
use pdfium_render::prelude::*;
use std::ffi::c_void;
type H = *mut c_void;
pub struct Library;
macro_rules! table {
 ($($name:ident($($arg:ident:$ty:ty),*)->$result:ty;)*)=>{
 $(
 #[allow(non_snake_case)]
 unsafe extern "system" fn $name($($arg:$ty),*)->$result {
 super::RUNTIME.with(|slot| slot.get().expect("bound PDFium").raw.$name($($arg as _),*) as _)
 }
 )*
 impl Library{
 pub fn get<T>(&self,s:&[u8])->Result<Box<*const c_void>,&'static str>{
 match s{
 $(s if s==concat!(stringify!($name),"\0").as_bytes()=>Ok(Box::new($name as *const c_void)),)*
 _=>Err("unsupported PDFium symbol")
 }
 }
 }
 }
}
table! {
 FPDFPage_CountObjects(o:H)->i32;
 FPDFPage_GetObject(o:H,i:i32)->H;
 FPDFFormObj_CountObjects(o:H)->i32;
 FPDFFormObj_GetObject(o:H,i:u32)->H;
 FPDFPageObj_GetMatrix(o:H,p:H)->i32;
 FPDFPageObj_GetType(o:H)->i32;
 FPDFPageObj_GetClipPath(o:H)->H;
 FPDFClipPath_CountPaths(o:H)->i32;
 FPDFClipPath_CountPathSegments(o:H,i:i32)->i32;
 FPDFClipPath_GetPathSegment(o:H,i:i32,j:i32)->H;
 FPDFPathSegment_GetPoint(o:H,x:*mut f32,y:*mut f32)->i32;
 FPDFTextObj_GetTextRenderMode(o:H)->i32;
 FPDFText_GetMatrix(t:H,i:i32,m:H)->i32;
 FPDFPageObj_GetFillColor(o:H,r:*mut u32,g:*mut u32,b:*mut u32,a:*mut u32)->i32;
 FPDFPageObj_GetStrokeColor(o:H,r:*mut u32,g:*mut u32,b:*mut u32,a:*mut u32)->i32;
 FPDFPageObj_GetBounds(o:H,l:*mut f32,b:*mut f32,r:*mut f32,t:*mut f32)->i32;
 FPDFPath_GetPathSegment(o:H,i:i32)->H;
 FPDFPathSegment_GetType(o:H)->i32;
 FPDFPathSegment_GetClose(o:H)->i32;
 FPDFPageObj_GetStrokeWidth(o:H,w:*mut f32)->i32;
 FPDFPath_CountSegments(o:H)->i32;
 FPDFPath_GetDrawMode(o:H,f:*mut i32,s:*mut i32)->i32;
}
