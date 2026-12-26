// tch finds libtorch through $LIBTORCH (set by box_env.sh). The linker would
// drop its CUDA library, because nothing here calls it directly, and CUDA would
// then look missing when the program runs. So keep it.
fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    if let Ok(dir) = std::env::var("LIBTORCH") {
        println!("cargo:rustc-link-search=native={dir}/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}/lib");
        if std::path::Path::new(&dir).join("lib/libtorch_cuda.so").exists() {
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg=-lc10_cuda");
            println!("cargo:rustc-link-arg=-ltorch_cuda");
        }
    }
}
