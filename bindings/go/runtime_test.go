package rapiddoc

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestInstallNative(t *testing.T) {
	for _, name := range []string{"engine", "../escape", "missing"} {
		var buf bytes.Buffer
		z := zip.NewWriter(&buf)
		entry, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = entry.Write([]byte("fixture")); err != nil {
			t.Fatal(err)
		}
		if err = z.Close(); err != nil {
			t.Fatal(err)
		}
		destination := filepath.Join(t.TempDir(), "installed")
		if installNative(bytes.NewReader(buf.Bytes()), destination, "engine", "wrong") == nil {
			t.Fatal("accepted invalid checksum")
		}
		valid := fmt.Sprintf("%x", sha256.Sum256(buf.Bytes()))
		err = installNative(bytes.NewReader(buf.Bytes()), destination, "engine", valid)
		if name != "engine" {
			if err == nil {
				t.Fatal("accepted invalid archive")
			}
			if _, err = os.Stat(destination); !os.IsNotExist(err) {
				t.Fatal("partial installation")
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(filepath.Join(destination, "engine"))
		if err != nil || string(data) != "fixture" {
			t.Fatal(err)
		}
	}
}
