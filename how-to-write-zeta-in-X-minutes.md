```rs
// Single line comment
// A package clause starts every source file.
package my::app;

import zeta::utils::array_list.DynamicArray;
import zeta::io;
import zeta::file.FileWriter;
import zeta::buf_writer.BufWriter;
import zeta::utils::mallocator.RawMallocator;
import zeta::utils::mallocator.Mallocator;

func main() {
    let mut writer: FileWriter = io.stdout();
    writer.writeln("Hello, world!");

    // for explicit buffering
    let mut buf_writer: BufWriter<FileWriter> = BufWriter.new(writer);
    buf_writer.write("Hello");
    buf_writer.writeln(", world!");
    // you may choose to `buf_writer.flush()` or wait until the scope ends and Drop semantics does what it does best.

  	// Call another function within this package.
  	beyond_hello();
}

// Functions have parameters in parentheses.
// If there are no parameters, empty parentheses are still required.
func beyond_hello() {
  	let x: i32 = 3;     // Variable assignment.
  	// "Short" declarations use := to infer the type, declare, and assign.
  	y := 4;
  	learn_types();
}

// Some built-in types and literals.
func learn_types() {
  	// Short declaration usually gives you what you want.
  	a_string := "Learn Zeta!"; // string type.

  	f := 3.14159; // f64, an 64-bit floating point number.

  	// var syntax with initializers.
  	let u: u32 = 7; // Unsigned, but implementation dependent size as with int.
  	let pi: f32 = (22.0 / 7);

  	learn_flow_control(); // Back in the flow.
}

func learn_flow_control() {
    // If statements will execute if condition in `if (condition)` equals true, for example, `1 == 1` returns true, while `1 == 2` returns false
  	if (true) {
    		// told you!
  	}
  	if (false) { // <----------------------------------------------|
  		// how?!                                                  \./
  	} else { // these else statements will execute if the `if (condition)` above does not execute because condition equaled false.
    	// told you!
  	}

    let u: bool = true;
    let a: bool = false;
    x := 42;

    match (x) {
        case 1 -> {},
        case 2 -> {},
        case _ -> {},
    }

    for (mut i := 0; i < 3; i += 1) {
        // use i
  	}

    borrow_checking_and_move_semantics();
}

interface Stringer {
  	func to_string(): str;
}

// Define Pair as a struct with two fields, ints named x and y.
struct Pair {
  	x: i32,
    y: i32
}

impl Pair by Stringer {
    func to_string(): str {
        return ""; // If you're new to programming, know ... means a placeholder, it is not a real value that would compile.
    }
}

impl Pair {
    func get_x(&this): i32 {
        return this.x;
    }

    func set_x(&mut this, x: i32) {
        this.x = x;
    }
}

func borrow_checking_and_move_semantics() {
    // Values in Zeta have a single owner.
    // When a value goes out of scope, it is automatically dropped.
    let mut pair: Pair = Pair {
        x: 1,
        y: 2,
    };

    // A borrow is a temporary reference to a value owned by someone else.
    // `&T` creates a shared (read-only) borrow.
    //
    // Multiple shared borrows may exist at the same time because none of
    // them can modify the value.
    let a: &Pair = &pair;
    let b: &Pair = &pair;

    a.get_x();
    b.get_x();

    // `&mut T` creates a mutable borrow.
    //
    // Unlike Rust, Zeta does NOT immediately reject creating this borrow
    // while `a` and `b` still exist.
    //
    // Instead, Zeta checks whether shared and mutable borrows are ever
    // *used* at the same time.
    let c: &mut Pair = &mut pair;

    // Since `a` and `b` are never used again after this point, the mutable
    // borrow is allowed.
    c.set_x(42);

    // The same rule also applies to multiple mutable borrows.
    //
    // Creating several mutable borrows is allowed.
    // What matters is that they are never used simultaneously.
    let mut mut_pair: Pair = Pair {
        x: 10,
        y: 20,
    };

    let mut_ref: &mut Pair = &mut mut_pair;

    mut_ref.set_x(30);

    // Some values own heap memory.
    //
    // DynamicArray owns its allocation and it is a heap allocated list that can grow dynamically, and it is a move-only type.
    // This is more useful sometimes than an array because it grows itself elegantly, but heap allocating has a higher overhead.
    // You use an DynamicArray most of the time, but you should be cautious when writing high performance hot code with this though (due to the heap allocations)
    // or if you want an array that never grows for correctness/performance reasons.
    let list: DynamicArray<i32> = DynamicArray.new();

    // This does NOT copy the DynamicArray.
    //
    // Ownership is moved from `list` into `moved`.
    // After this assignment, `moved` becomes the new owner.
    let moved: DynamicArray<i32> = list;

    // Since ownership has moved away, `list` is no longer valid.
    //
    // Uncommenting the following line would be a compile-time error.
    //
    // list.push(456);

    // `moved` is now the only owner of the DynamicArray.
    // moved.push(123);

    // Primitive numeric types implement Copy.
    //
    // Assigning them copies the value instead of moving ownership.
    // Something that is Copy should be trivial to copy in memory, such as numbers, pointers, references, etc.
    let x: i32 = 123;
    let y: i32 = x;

    // Since `x` was copied rather than moved,
    // both variables remain valid.
    let z: i32 = x + y;

    // The following function intentionally contains examples that fail to
    // compile, demonstrating what Zeta's borrow checker prevents.
    // error_with_borrow_checking_and_move_semantics();
}

func borrow_checking_and_move_semantics_with_arrays() {
    // Arrays are values that directly contain their elements.
    //
    // This array lives entirely on the stack because its size is known
    // at compile time.
    let mut arr: [4]i64 = [1, 2, 3, 4];

    // A shared borrow allows reading the array without taking ownership.
    let a: &[4]i64 = &arr;
    let b: &[4]i64 = &arr;

    // You're allowed to get immutable borrows
    let abc: &i64 = &arr[0];

    // Multiple shared borrows may exist simultaneously and use it
    let first: &i64 = &a[0];
    let second: &i64 = &b[1];

    // In fact, it's possible to get an exclusive alias to the second element even while we hold immutable references to `arr`.
    // The compiler makes sure nothing overlaps.
    let third: &mut i64 = &mut arr[2];

    let len: usize = arr.len;

    // A mutable borrow allows modifying the array.
    //
    // Like all borrows in Zeta, conflicts are checked when the borrows
    // are used, not when they are created.
    let c: &mut [4]i64 = &mut arr;

    // `a` and `b` are never used again, so this is accepted.
    c[0] = 42;

    // Multiple mutable borrows may also exist.
    let mut other: [4]i64 = [10, 20, 30, 40];

    let left: &mut [4]i64 = &mut other;

    // Since `left` mutates a thing in the array,
    // `right` may safely modify different things in the same array.
    left[0] = 15;

    // Modifying one array does not affect the other.
    arr[0] = 100;
}

// Comment this function away for the app to compile!
func error_with_borrow_checking_and_move_semantics() {
    let mut pair: Pair = Pair {
        x: 1,
        y: 2,
    };

    let read: &Pair = &pair;
    let write: &mut Pair = &mut pair;

    // ERROR:
    // `read` and `write` are both used here.
    read.get_x();
    write.set_x(10);
    read.get_x();

    let mut pair2: Pair = Pair {
        x: 5,
        y: 6,
    };

    // ERROR:
    // Two mutable borrows are active at the same time
    let a: &mut Pair = &mut pair2;
    let b: &mut Pair = &mut pair2;

    a.set_x(1);
    b.set_x(2);

    let mut value: Pair = Pair {
        x: 0,
        y: 0,
    };

    let borrow: &Pair = &value;

    // ERROR:
    // Cannot move while a borrow is later used.
    let moved = value;
    borrow.get_x();

    let list: DynamicArray<i32> = DynamicArray.new();

    let other: DynamicArray<i32> = list;

    // ERROR:
    // Ownership was moved into `other`.
    list.push(5);

    let mut pair3: Pair = Pair {
        x: 1,
        y: 2,
    };

    let borrow2: &mut Pair = &mut pair3;

    // ERROR:
    // Cannot move while mutably borrowed.
    let moved_pair: Pair = pair3;
    borrow2.set_x(10);
}


```
