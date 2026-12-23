import io.github.rapidai.rapiddoc.RapidDoc;
import java.nio.charset.StandardCharsets;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.util.Collections;
import java.util.HexFormat;

public class Bench {
  public static void main(String[] args) throws Exception {
    var path = Paths.get(args[0]);
    var digest = MessageDigest.getInstance("SHA-256");
    try (var engine = RapidDoc.builder().device("cpu").progressLogging(false)
        .modelDirectory(Paths.get(System.getenv("RAPID_MODELS_DIR"))).allowDownload(false)
        .formulaEnabled(false).tableEnabled(false)
        .layoutConfig(Collections.singletonMap("docvortex_mode", "off")).build()) {
      for (int i = 0; i < Integer.parseInt(args[1]); i++) {
        long start = System.nanoTime();
        var doc = engine.parse(path);
        long elapsed = System.nanoTime() - start;
        byte[] bytes = doc.getMarkdown().getBytes(StandardCharsets.UTF_8);
        System.out.println("PDF " + elapsed + " " + HexFormat.of().formatHex(digest.digest(bytes)));
      }
    }
  }
}
