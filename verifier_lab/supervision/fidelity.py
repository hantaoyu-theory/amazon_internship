"""Conservative match of the ordered syntax trees up to consistent symbol renaming."""

from .solver import parse


def structure(premises, conclusion):
    predicates = {}
    constants = {}

    def tree(form):
        vs, ast = parse(form)

        def name(t):
            if t in vs:
                return ("bound", vs.index(t))
            return ("const", constants.setdefault(t, len(constants)))

        def node(a):
            if a[0] == "pred":
                return (
                    "pred",
                    predicates.setdefault(a[1], len(predicates)),
                    tuple(map(name, a[2])),
                )
            return (a[0], *map(node, a[1:]))

        return len(vs), node(ast)

    return tuple(tree(f) for f in premises), tree(conclusion)


def matches(text, reference):
    from .benchmark import decode

    try:
        p, q = decode(text)
        return structure(p, q) == structure(
            reference["premises"], reference["conclusion"]
        )
    except (ValueError, RecursionError, TypeError):
        return False
