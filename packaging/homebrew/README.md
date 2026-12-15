# Homebrew

`stardust.rb` is the formula for a Homebrew tap, so people can run:

```bash
brew install farilyaz/tap/stardust
```

It installs both engines, `stardust` and `starwanderer`. It builds the tagged release from source (Rust is pulled in only for the build)
and runs `bench` and a UCI handshake as its test.

## Publishing the tap (once)

1. Create the public repository `farilyaz/homebrew-tap` (Homebrew finds
   `farilyaz/tap` there by that name).
2. Point the formula at a release that has `starwanderer` (`update.sh <tag>`; v1.0.0 does not).
   Copy `stardust.rb` to `Formula/stardust.rb` in it and push.
3. Check it: `brew install farilyaz/tap/stardust && brew test stardust`.
4. Add the `brew install` line to the README's Install section.

## Each release

```bash
packaging/homebrew/update.sh v1.1.0
```

That points the formula at the new tag's source archive and its checksum.
Copy the result into the tap as above.
