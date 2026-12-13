package rapiddoc

import (
	"archive/zip"
	"crypto/sha256"
	_ "embed"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

//go:embed native.sha256
var nativeLock string

func nativeLibrary(allowDownload bool) (string, error) {
	system := map[string]string{"windows": "windows", "linux": "linux", "darwin": "macos"}[runtime.GOOS]
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	lib := map[string]string{"windows": "rapid_doc_c.dll", "linux": "librapid_doc_c.so", "darwin": "librapid_doc_c.dylib"}[runtime.GOOS]
	if system == "" || arch == "" {
		return "", fmt.Errorf("unsupported native SDK: %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	if exe, err := os.Executable(); err == nil {
		local := filepath.Join(filepath.Dir(exe), "runtime", lib)
		if stat, err := os.Stat(local); err == nil && stat.Mode().IsRegular() {
			return local, nil
		}
	}
	suffix := "-" + system + "-" + arch + ".zip"
	for _, line := range strings.Split(nativeLock, "\n") {
		fields := strings.Fields(line)
		if len(fields) != 2 || len(fields[0]) != 64 || !strings.HasSuffix(fields[1], suffix) {
			continue
		}
		digest, name := fields[0], fields[1]
		version := strings.TrimSuffix(strings.TrimPrefix(name, "rapiddoc-native-"), suffix)
		root, err := os.UserCacheDir()
		if err != nil {
			return "", err
		}
		dir := filepath.Join(root, "rapid_doc", "native", digest)
		path := filepath.Join(dir, lib)
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
			return path, nil
		}
		if !allowDownload {
			return "", fmt.Errorf("native SDK missing and downloads disabled: %s", path)
		}
		url := "https://github.com/RapidAI/RapidDoc/releases/download/sdk-v" + version + "/" + name
		client := http.Client{Timeout: 5 * time.Minute}
		resp, err := client.Get(url)
		if err != nil {
			return "", err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return "", fmt.Errorf("native SDK %s: %s", name, resp.Status)
		}
		if err := installNative(resp.Body, dir, lib, digest); err != nil {
			return "", err
		}
		return path, nil
	}
	return "", fmt.Errorf("no published native SDK for %s-%s; set Config.LibraryPath or RAPIDDOC_NATIVE_LIBRARY", system, arch)
}

func installNative(source io.Reader, dir, lib, digest string) error {
	parent := filepath.Dir(dir)
	if err := os.MkdirAll(parent, 0700); err != nil {
		return err
	}
	tmp, err := os.MkdirTemp(parent, ".install-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	file, err := os.Create(filepath.Join(tmp, "archive.zip"))
	if err != nil {
		return err
	}
	defer file.Close()
	hash := sha256.New()
	size, err := io.Copy(io.MultiWriter(file, hash), io.LimitReader(source, 512<<20))
	if err != nil {
		return err
	}
	if fmt.Sprintf("%x", hash.Sum(nil)) != digest {
		return fmt.Errorf("native SDK SHA-256 mismatch")
	}
	archive, err := zip.NewReader(file, size)
	if err != nil {
		return err
	}
	bundle := filepath.Join(tmp, "runtime")
	for _, entry := range archive.File {
		name := filepath.FromSlash(entry.Name)
		if !filepath.IsLocal(name) || !entry.Mode().IsRegular() {
			return fmt.Errorf("invalid SDK entry: %s", name)
		}
		target := filepath.Join(bundle, name)
		if err = os.MkdirAll(filepath.Dir(target), 0700); err != nil {
			return err
		}
		input, err := entry.Open()
		if err != nil {
			return err
		}
		output, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			input.Close()
			return err
		}
		_, err = io.Copy(output, input)
		input.Close()
		closeErr := output.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
	}
	if info, err := os.Stat(filepath.Join(bundle, lib)); err != nil || !info.Mode().IsRegular() {
		return fmt.Errorf("native SDK missing %s", lib)
	}
	if err := os.Rename(bundle, dir); err != nil {
		// Another process may have installed the identical archive first.
		if info, e := os.Stat(filepath.Join(dir, lib)); e != nil || !info.Mode().IsRegular() {
			return err
		}
	}
	return nil
}
