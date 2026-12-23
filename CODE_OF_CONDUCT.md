 # Code of Conduct
Zeta is an engineering project built around the pursuit of a fast, safe, and practical systems programming language.

To maintainers and contributors, you should:
- welcome others and be inclusive
- validate and appreciate the skills and accomplishments of one another
- help another accomplish another's goals, accepting constructive criticisms

**The rule is simple: AI may help us reason about code, but all code contributed to the canonical Zeta codebase must be written by humans with no exceptions made.**

# AI Policy

Contributors are responsible for everything they submit. They must understand the problem, make the relevant engineering decisions, write the implementation, and verify its correctness.

AI is a tool for research, analysis, and reasoning, not a substitute for engineering judgment, and generating code that happens to compile does not demonstrate that its author understands the implementation.

This policy is not an attempt to prohibit AI from software development altogether. It establishes a clear boundary between using AI to improve one's engineering and delegating the engineering itself.

To combat these AI usage policies, you can always ask:
- How the code works,
- how would you write a specific concept and lay it out in the Zeta compiler,
- where the implementation of X resides,
- and other similar questions.

## Permitted Uses of AI

AI tools may be used for the following purposes:

- **Research:** Investigating algorithms, compiler architectures, programming language design, memory models, optimization techniques, relevant literature, and existing implementations.
- **Review:** Reviewing the human-written code for any errors, soundness issues or bugs.
- **Analysis:** Examining existing code, identifying potential bugs, investigating performance bottlenecks, finding overlooked edge cases, and questioning existing assumptions.
- **Design discussions:** Exploring architectural alternatives, discussing algorithms, evaluating trade-offs, and examining the implications of different design decisions.
- **Code review assistance:** Asking AI to analyze human-written code, identify potential problems, challenge assumptions, and suggest areas requiring further investigation.
- **Optimization research:** Investigating possible macro optimizations, hot-path improvements, vectorization opportunities, and alternative algorithms.
- **Explanations:** Understanding unfamiliar concepts, interpreting errors, studying existing implementations, and learning about relevant technical subjects.

While it is encouraged to not rely as much on AI (meaning, if you don't need AI and could instead ask someone who's experienced in the Zeta programming language implementation, it's preferable to do so), it is completely allowed to use AI on the zeta programming languages while following the former conditions. 

AI suggestions are not authoritative, and the responsibility for all engineering decisions remains with the contributor.

## Absolute Prohibition on LLM-Generated Code

**No LLM-generated code may be contributed to the canonical Zeta codebase and exceptions will not be made.**

All implementation code must be authored by humans, including code that is repetitive, mechanical, trivial, or otherwise straightforward to generate automatically.

You cannot use LLMs to:
- Write any documentation meant to be read by users of Zeta and/or contributors of Zeta
- Write any code that reaches the main branch
- Editing text, including fixing spelling or grammatical errors.
