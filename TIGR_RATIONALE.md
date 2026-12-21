# TIGR rationale

## Assumptions

1. The code will be used by only a few users.
2. We want to rely on free libraries only. Here, free means open source: we do not have to pay for it, which keeps the research open and accessible and respects the FAIR principles (Findable, Accessible, Interoperable, Reusable).
3. The code must be correct: we need to minimize the risk of bugs. Therefore, it must be tested.
4. The main computational core must be reasonably optimized.
5. There is no clear future development of TIGR.
6. We must be focused: TIGR is not the goal of our research.

## Principles

1. Because of assumption 6, the core of the code must be reusable, so that we never have to modify it for a new test case. This makes our work more efficient, since it means less boilerplate and the reuse of tested functions.

2. Because of assumption 6, we cannot copy and paste the code for each case and modify it. I (Enrico) have to run at least 10 cases, and that would take too long.

3. Because of assumption 2, we use Python for the interface to the computational core: it is well known, easy to read and easy to use. This makes it easier to create new simulations without thinking about code optimization, and without touching the complicated, optimized core.

4. Because of assumptions 1 and 5, we implement only what we need and do not generalize to possible future scenarios (e.g. general initial conditions are missing, and only PML and PMC boundary conditions are supported).

5. Mathematics is the well-established language for technical and abstract concepts, so we stick with it in both the paper and the code. The code should be reasonably similar to what is written in the paper. For example, a source term is a function from (position, time) to a value both in paper and code, making the code intuitive becasue it relies on well-established language.

6. Because of assumption 6, code readability is important: it makes our work more efficient.

7. Because of assumption 3, we implement tests: whenever an analytical solution is available, the numerical result is compared against it.

8. Because of assumption 6, we avoid classes as much as possible and prefer functions with a clear input and output, so that it is clearer what they do. The code aims at a linear logic, not a convoluted one, and the functions follow the language of mathematics, as in principle 5.
