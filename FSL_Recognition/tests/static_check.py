"""Run:  python -m tests.static_check src.main ui.app ...   (or use  python -m tests.run_all --static)

Poor man's pyflakes: finds names that do not exist and self.attributes that are never defined.
Needed because tkinter cannot run in this sandbox, so most of app.py is never executed by tests."""
import ast, builtins, importlib, symtable, sys, types
from unittest.mock import MagicMock

def install_fake_tk():
    fake = MagicMock(name="tkinter"); fake.TclError = type("TclError", (Exception,), {})
    for name in ("ttk", "filedialog", "messagebox"):
        setattr(fake, name, MagicMock(name=name)); sys.modules[f"tkinter.{name}"] = getattr(fake, name)
    sys.modules["tkinter"] = fake
    import PIL; fake_pil = MagicMock(name="ImageTk"); PIL.ImageTk = fake_pil; sys.modules["PIL.ImageTk"] = fake_pil

def main_guard_names(tree):
    """Names assigned inside `if __name__ == "__main__":` (they exist only when the file is run directly)."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in ast.dump(node.test):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store): names.add(sub.id)
    return names

def undefined_globals(module):
    source = open(module.__file__).read(); problems = []; guard = main_guard_names(ast.parse(source))
    def walk(table):
        for sym in table.get_symbols():
            if sym.is_global() and sym.is_referenced() and not hasattr(module, sym.get_name()) and not hasattr(builtins, sym.get_name()) and sym.get_name() not in guard:
                problems.append(f"{module.__name__}: name '{sym.get_name()}' used in '{table.get_name()}' is not defined/imported")
        for child in table.get_children(): walk(child)
    walk(symtable.symtable(source, module.__file__, "exec")); return problems

def missing_self_attrs(path):
    tree = ast.parse(open(path).read()); problems = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        defined = set()
        for node in ast.walk(cls):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): defined.add(node.name)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and isinstance(node.ctx, ast.Store): defined.add(node.attr)
        for node in cls.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    for name_node in ast.walk(target):
                        if isinstance(name_node, ast.Name): defined.add(name_node.id)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name): defined.add(node.target.id)
        for node in ast.walk(cls):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and isinstance(node.ctx, ast.Load) and node.attr not in defined:
                problems.append(f"{path}:{node.lineno}: self.{node.attr} is read but never assigned in class {cls.name}")
    return problems

def unused_imports(path):
    tree = ast.parse(open(path).read()); imported = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: imported[(a.asname or a.name).split(".")[0]] = n.lineno
        elif isinstance(n, ast.ImportFrom):
            for a in n.names: imported[a.asname or a.name] = n.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    return [f"{path}:{ln}: '{name}' imported but unused" for name, ln in imported.items() if name not in used]

if __name__ == "__main__":
    install_fake_tk(); allp = []
    for modname in sys.argv[1:]:
        mod = importlib.import_module(modname)
        allp += undefined_globals(mod) + missing_self_attrs(mod.__file__) + unused_imports(mod.__file__)
    print("\n".join(allp) if allp else "static check: no problems found"); sys.exit(1 if allp else 0)
