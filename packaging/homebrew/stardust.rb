# Homebrew formula for the Stardust chess engine. It belongs in the tap
# repository (github.com/farilyaz/homebrew-tap, as Formula/stardust.rb);
# packaging/homebrew/update.sh rewrites the version and checksum for a new tag.
# v1.0.0 predates starwanderer: point it at a newer tag before publishing.
class Stardust < Formula
  # Installs two engines: stardust (hand-written pruning) and starwanderer
  # (the learned move pruner built in, experimental).
  desc "UCI chess engines with a built-in NNUE evaluator"
  homepage "https://github.com/farilyaz/Stardust"
  url "https://github.com/farilyaz/Stardust/archive/refs/tags/v1.0.0.tar.gz"
  sha256 "7293915dfbd6ed7c1eee9be582e0d83358ff92b2cb424cc814bfb1bad2a6ee6e"
  license "MIT"
  head "https://github.com/farilyaz/Stardust.git", branch: "main"

  depends_on "rust" => :build

  def install
    # Built on the user's machine, so use every instruction its CPU has.
    ENV.append "RUSTFLAGS", "-C target-cpu=native" unless build.bottle?
    system "cargo", "install", *std_cargo_args
    prefix.install_metafiles
  end

  test do
    {
      "stardust"     => "Stardust",
      "starwanderer" => "StarWanderer",
    }.each do |exe, name|
      assert_match(/^\d+ nodes/, shell_output("#{bin}/#{exe} bench"))
      uci = pipe_output(bin/exe, "uci\nisready\nposition startpos\ngo depth 6\nquit\n")
      assert_match "id name #{name}", uci
      assert_match "uciok", uci
      assert_match(/^bestmove [a-h][1-8][a-h][1-8]/, uci)
    end
  end
end
