###### Come chat at [our discord server](https://discord.gg/VXGk2jjuzc)!

# Introduction

A strictly low-level systems programming language focused on concurrency and memory safety.

**Linux x86_64 only for now.**

<details> <summary>Dedicated example of zeta's syntax</summary>

```rs
package input;

import zeta::io;
import zeta::file.File;
import zeta::file.FileWriter;
import zeta::file.FileReader;
import zeta::result.Result;
import zeta::io_error.IOError;

Point :: struct {
    x: i64,
    y: i64,
};

Line :: struct {
    start: Point,
    end: Point,
};

main :: func(): i64 {
    io.stdout().writeln("=== uninit Success Suite ===");

    let mut scalar: i64 = uninit;
    scalar = 42;
    if (scalar == 42) {
        io.stdout().writeln("[PASS] scalar uninit write-then-read");
    } else {
        io.stdout().writeln("[FAIL] scalar value wrong (unreachable)");
        return 1;
    }

    let mut branchy: i64 = uninit;
    if (scalar == 42) {
        branchy = 10;
    } else {
        branchy = 20;
    }
    
    if (branchy == 10) {
        io.stdout().writeln("[PASS] conditional uninit merge (both arms init)");
    } else {
        io.stdout().writeln("[FAIL] unexpected branch result");
        return 1;
    }

    let mut p: Point = uninit;
    p.x = 1;
    p.y = 2;
    let sum: i64 = p.x + p.y;
    if (sum == 3) {
        io.stdout().writeln("[PASS] struct field-level uninit tracking");
    } else {
        io.stdout().writeln("[FAIL] struct field sum wrong");
        return 2;
    }

    let mut line: Line = uninit;
    line.start.x = 0;
    line.start.y = 0;
    line.end.x = 5;
    line.end.y = 5;
    
    let dx: i64 = line.end.x - line.start.x;
    let dy: i64 = line.end.y - line.start.y;
    if (dx == 5 && dy == 5) {
        io.stdout().writeln("[PASS] nested struct uninit tracking");
    } else {
        io.stdout().writeln("[FAIL] nested struct math wrong");
        return 3;
    }

    
    let mut arr: [4]i64 = uninit;
    arr[0] = 100;
    arr[1] = 200;
    arr[2] = 300;
    arr[3] = 400;
    
    let a0: i64 = arr[0];
    let a3: i64 = arr[3];
    if (a0 == 100 && a3 == 400) {
        io.stdout().writeln("[PASS] array uninit per-element tracking");
    } else {
        io.stdout().writeln("[FAIL] array element mismatch");
        return 4;
    }

    let ar: &mut i64 = &mut arr[2];
    *ar = 30;
    io.stdout().writeln("[PASS] mutable reborrow into an already-initialized array slot");

    let mut cell: i64 = uninit;
    fill(&mut cell);
    if (cell == 7) {
        io.stdout().writeln("[PASS] &mut borrow into uninit storage, initialized by callee");
    } else {
        io.stdout().writeln("[FAIL] fill() did not set expected value");
        return 5;
    }

    let mut owner: Point = uninit;
    owner.x = 9;
    owner.y = 9;
    let moved: Point = owner;
    
    if (moved.x == 9 && moved.y == 9) {
        io.stdout().writeln("[PASS] move out of a fully-initialized uninit-declared value");
    } else {
        io.stdout().writeln("[FAIL] moved struct fields wrong");
        return 6;
    }

    let mut counter: i64 = uninit;
    counter = 1;
    counter = 2;
    if (counter == 2) {
        io.stdout().writeln("[PASS] reinitializing an already-initialized place");
    } else {
        io.stdout().writeln("[FAIL] reassignment failed");
        return 7;
    }

    let mut f: File = match (File.create("./build/uninit_test.txt")) {
        case Result.Ok { value } -> value,
        case Result.Err { error } -> {
            io.stdout().writeln("[FAIL] could not create file for uninit I/O test");
            return 8;
        },
    };
    let mut writer: FileWriter = f.writer();
    let write_res: Result<usize, IOError> = writer.write_all("uninit-io-check".as_bytes());
    let close_res: Result<void, IOError> = f.close();

    let mut rf: File = match (File.open("./build/uninit_test.txt")) {
        case Result.Ok { value } -> value,
        case Result.Err { error } -> {
            io.stdout().writeln("[FAIL] could not reopen file for uninit I/O test");
            return 9;
        },
    };
    let mut io_buf: [16]u8 = uninit;
    let mut reader: FileReader = rf.reader();
    let n: usize = match (unsafe { reader.read_raw(&mut io_buf[0..<16]) }) {
        case Result.Ok { value } -> value,
        case Result.Err { error } -> 0,
    };

    io.stdout().writeln("=== All uninit checks passed ===");
    return 0;
}

func fill(x: &mut i64) {
    *x = 7;
}

func consume_pair(a: &mut i64, b: &mut i64) {
}
```
</details>

### Why Zeta?
- Reliability: Robust applications that adhere to memory safe patterns by default.
- Performance: Build high performance applications with no garbage collector, whether it's a low-level operating system, a kernel-level AC, a code editor or a backend for your website!
- Ease of use: Thanks to Zeta's [state-of-the-art borrow checker](https://gist.github.com/FlameyosSnowy/a49a35ba006238be55d8c3e410c31061), you can write borrow-checked applications easily!

# Install Zeta (Linux)
#### Currently supported platform: Linux x86_64.

The recommended way to install Zeta is through the official release archive.

The archive contains the complete Zeta toolchain, which is zeta-lang (the compiler), zeta-lsp, zetaup (toolchain updater) and the standard library.

(Build system coming in 0.4.0-alpha!)

## Quick Install

<details> <summary>Install from release archive</summary>

Download the latest release:

```
curl -LO https://github.com/Voxon-Development/zeta-lang/releases/latest/download/zeta-linux-x86_64.tar.gz
```

Extract it:

```
tar -xzf zeta-linux-x86_64.tar.gz
cd zeta-linux-x86_64
```


```
mkdir -p ~/.local/bin
mkdir -p ~/.local/share/zeta

cp zeta-lang zeta-lsp zetaup ~/.local/bin/
cp -r ./lib ~/.local/share/zeta/
cp ./zeta_rt.c ~/.local/share/zeta/
```

## Configure PATH

If `~/.local/bin` is not already in your PATH, configure it using your shell:

<details> <summary>Bash</summary>

echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

</details>

<details>
<summary>Fish</summary>

fish_add_path $HOME/.local/bin

</details>

## Verify Installation
```
zeta-lang --version
zeta-lsp --version
zetaup --version
```

You are now ready to use Zeta!

</details>

# Updating Zeta

Zeta includes a toolchain updater¹ that keeps the compiler, language server, and standard library synchronized.

Run:

```bash
zetaup upgrade
```

To see more details:

```bash
zetaup --verbose upgrade
```

¹ the toolchain updater (zetaup) must be updated manually using the steps above, zetaup cannot update itself.

---

# Building from Source (Linux)

Building from source is intended for contributors and compiler developers.

## Prerequisites

This project requires a minimum of rustc 1.102.0-nightly.

```bash
rustup install nightly
```

## Clone and Build

```bash
git clone https://github.com/Voxon-Development/zeta-lang.git
cd zeta-lang

cargo build --release --bin zeta-lang
cargo build --release --bin zeta-lsp
cargo build --release --bin zetaup
```

This produces:

```text
target/release/
--- zeta-lang
--- zeta-lsp
--- zetaup
```

You can install the locally built binaries:

```bash
mkdir -p ~/.local/bin

cp target/release/zeta-lang ~/.local/bin/
cp target/release/zeta-lsp ~/.local/bin/
cp target/release/zetaup ~/.local/bin/
```

The standard library is available in the repository under:

```text
lib/
```

# License
Apache 2.0
