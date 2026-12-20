#!/usr/bin/env python3
"""vkac - the Vu4ka compiler.

Vu4ka (.vka2 for 2D, .vkal for 3D) is a small, modern shader + pipeline
language with a Vulkan-style resource model.  vkac compiles it to:

  * GLSL 450 (Vulkan flavour, one file per shader stage)
  * a JSON pipeline manifest (bindings, vertex layout, fixed-function state)
  * a C header (std140 uniform structs, vertex layouts, shader file names)
  * SPIR-V (optional, through glslangValidator when it is installed)

Pure Python 3, no dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

VERSION = "0.1.0"

# --------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------


class VkaError(Exception):
    def __init__(self, msg, line=0, col=0):
        super().__init__(msg)
        self.msg = msg
        self.line = line
        self.col = col


# --------------------------------------------------------------------------
# lexer
# --------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"""
     (?P<ws>\s+)
    |(?P<lc>//[^\n]*)
    |(?P<bc>/\*.*?\*/)
    |(?P<num>(?:\d+\.(?!\.)\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?u?)
    |(?P<id>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<op>\.\.=|\.\.|->|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|<<|>>
            |[{}()\[\];:,.@+\-*/%<>=!&|^~?])
    """,
    re.X | re.S,
)


@dataclass
class Tok:
    kind: str  # id | num | op
    text: str
    line: int
    col: int
    sp: bool = False  # whitespace before this token in the source


def bad_name(text):
    """Why `text` cannot be a user-declared name, or None if it is fine."""
    if text in KEYWORDS:
        return "is a Vu4ka keyword"
    if text in TYPES or text in BUILTIN_VARS:
        return "is a built-in name"
    if text in GLSL_RESERVED or text.startswith("gl_"):
        return "is reserved (it would break the generated GLSL)"
    return None


def lex(src: str):
    toks = []
    pos = 0
    line = 1
    line_start = 0
    sp = False
    n = len(src)
    while pos < n:
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise VkaError(f"unexpected character {src[pos]!r}", line, pos - line_start + 1)
        kind = m.lastgroup
        text = m.group()
        if kind in ("ws", "lc", "bc"):
            sp = True
        else:
            toks.append(Tok(kind, text, line, pos - line_start + 1, sp))
            sp = False
        nl = text.count("\n")
        if nl:
            line += nl
            line_start = pos + text.rfind("\n") + 1
        pos = m.end()
    return toks


# --------------------------------------------------------------------------
# types
# --------------------------------------------------------------------------

SCALARS = {"f32": "float", "i32": "int", "u32": "uint", "bool": "bool"}
VEC_KIND = {"vec": "f32", "ivec": "i32", "uvec": "u32"}
TYPES = dict(SCALARS)
for _p in VEC_KIND:
    for _n in (2, 3, 4):
        TYPES[f"{_p}{_n}"] = f"{_p}{_n}"
for _n in (2, 3, 4):
    TYPES[f"mat{_n}"] = f"mat{_n}"

# (size, alignment) in bytes under std140, and vertex attribute size
VEC_LEN = {}
for _t in TYPES:
    m_ = re.fullmatch(r"(?:vec|ivec|uvec)(\d)", _t)
    if m_:
        VEC_LEN[_t] = int(m_.group(1))


def glsl_type(t):
    return TYPES[t]


def is_scalar(t):
    return t in ("f32", "i32", "u32", "bool")


def is_vec(t):
    return t in VEC_LEN


def is_mat(t):
    return t.startswith("mat")


def vec_base(t):
    """Scalar kind of a vector type: vec3 -> f32, ivec2 -> i32, uvec4 -> u32."""
    return {"v": "f32", "i": "i32", "u": "u32"}[t[0]]


def is_int_type(t):
    return t in ("i32", "u32") or (is_vec(t) and t[0] in "iu")


def vec_of(kind, n):
    prefix = {"f32": "vec", "i32": "ivec", "u32": "uvec"}[kind]
    return f"{prefix}{n}" if n > 1 else kind


def std140(t):
    """(size, align) of a type under std140."""
    if is_scalar(t):
        return 4, 4
    if is_vec(t):
        n = VEC_LEN[t]
        return {2: (8, 8), 3: (12, 16), 4: (16, 16)}[n]
    if is_mat(t):
        n = int(t[3])
        return n * 16, 16
    raise VkaError(f"type {t} cannot be used in a uniform block")


def attr_size(t):
    if is_scalar(t):
        return 4
    if is_vec(t):
        return 4 * VEC_LEN[t]
    raise VkaError(f"type {t} cannot be a vertex attribute")


VK_FORMAT = {
    ("f32", 1): ("R32_SFLOAT", 100), ("f32", 2): ("R32G32_SFLOAT", 103),
    ("f32", 3): ("R32G32B32_SFLOAT", 106), ("f32", 4): ("R32G32B32A32_SFLOAT", 109),
    ("i32", 1): ("R32_SINT", 99), ("i32", 2): ("R32G32_SINT", 102),
    ("i32", 3): ("R32G32B32_SINT", 105), ("i32", 4): ("R32G32B32A32_SINT", 108),
    ("u32", 1): ("R32_UINT", 98), ("u32", 2): ("R32G32_UINT", 101),
    ("u32", 3): ("R32G32B32_UINT", 104), ("u32", 4): ("R32G32B32A32_UINT", 107),
}


def vk_format(t):
    if is_scalar(t):
        return VK_FORMAT[(t, 1)]
    return VK_FORMAT[(vec_base(t), VEC_LEN[t])]


GLSL_RESERVED = set(
    """input output filter buffer shared common partition active layout patch flat
    smooth centroid precise main uniform in out inout attribute varying coherent
    volatile restrict readonly writeonly subroutine invariant float int uint double
    void struct switch case default do class union enum typedef template this inline
    noinline extern external interface long short half fixed unsigned superp public
    static goto sizeof cast namespace using asm resource lowp mediump highp
    sampler2D vec2 vec3 vec4 mat2 mat3 mat4 bool true false""".split()
) - set(TYPES) - {"true", "false"}

GLSL_BUILTIN_FUNCS = set(
    """dot length distance normalize abs sign floor ceil fract sqrt inversesqrt exp exp2
    log log2 sin cos tan asin acos atan radians degrees pow max min clamp mix mod
    reflect refract cross faceforward round trunc step smoothstep transpose inverse
    determinant any all texture textureSize texelFetch dFdx dFdy fwidth""".split()
)

BUILTIN_VARS = {"position", "frag_coord", "vertex_index", "instance_index", "front_facing"}

KEYWORDS = {"module", "const", "uniform", "texture", "fn", "vertex", "fragment",
            "pipeline", "let", "var", "if", "else", "for", "in", "while", "loop",
            "return", "break", "continue", "discard"}

# --------------------------------------------------------------------------
# AST
# --------------------------------------------------------------------------


@dataclass
class Param:
    name: str
    type: str
    line: int = 0


@dataclass
class Const:
    name: str
    type: str
    expr: list
    line: int = 0


@dataclass
class Uniform:
    name: str
    fields: list  # [(name, type)]
    line: int = 0


@dataclass
class Texture:
    name: str
    line: int = 0


@dataclass
class Fn:
    name: str
    params: list
    ret: str | None
    body: list
    line: int = 0


@dataclass
class Stage:
    kind: str  # vertex | fragment
    name: str
    params: list
    outputs: list
    body: list
    line: int = 0


@dataclass
class Pipeline:
    name: str
    props: dict  # key -> (value, line)
    line: int = 0


@dataclass
class Module:
    name: str = "unnamed"
    consts: list = field(default_factory=list)
    uniforms: list = field(default_factory=list)
    textures: list = field(default_factory=list)
    fns: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    pipelines: list = field(default_factory=list)
    order: list = field(default_factory=list)  # declaration order of resources


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------


class Parser:
    def __init__(self, toks, profile):
        self.t = toks
        self.i = 0
        self.profile = profile
        self.mod = Module()

    # helpers
    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def err(self, msg, tok=None):
        tok = tok or self.peek() or (self.t[-1] if self.t else None)
        if tok is None:
            raise VkaError(msg, 1, 1)
        raise VkaError(msg, tok.line, tok.col)

    def next(self):
        tok = self.peek()
        if tok is None:
            self.err("unexpected end of file")
        self.i += 1
        return tok

    def accept(self, text):
        tok = self.peek()
        if tok and tok.text == text and tok.kind != "num":
            self.i += 1
            return tok
        return None

    def expect(self, text):
        tok = self.peek()
        if not tok or tok.text != text:
            got = repr(tok.text) if tok else "end of file"
            self.err(f"expected {text!r}, found {got}", tok)
        self.i += 1
        return tok

    def ident(self, what="a name"):
        tok = self.peek()
        if not tok or tok.kind != "id":
            got = repr(tok.text) if tok else "end of file"
            self.err(f"expected {what}, found {got}", tok)
        self.i += 1
        return tok

    def decl_name(self, what):
        tok = self.ident(f"{what} name")
        why = bad_name(tok.text)
        if why:
            self.err(f"{tok.text!r} {why} and cannot be used as a {what} name; pick another name", tok)
        return tok

    def type(self):
        tok = self.ident("a type")
        if tok.text not in TYPES:
            self.err(f"unknown type {tok.text!r} (try f32, i32, u32, bool, vec2..vec4, ivecN, uvecN, mat2..mat4)", tok)
        if self.profile == "2d" and tok.text == "mat4":
            self.err("mat4 is not available in 2D (.vka2); use mat3 for 2D transforms, or switch to a .vkal file", tok)
        return tok.text

    def block(self):
        """Parse '{ ... }' and return the inner tokens."""
        open_tok = self.expect("{")
        depth = 1
        start = self.i
        while depth:
            tok = self.next()
            if tok.text == "{":
                depth += 1
            elif tok.text == "}":
                depth -= 1
        return self.t[start:self.i - 1] if self.i - 1 >= start else []

    # grammar
    def parse(self):
        m = self.mod
        while self.peek():
            tok = self.peek()
            kw = tok.text if tok.kind == "id" else None
            if kw == "module":
                self.i += 1
                m.name = self.ident("a module name").text
                self.expect(";")
            elif kw == "const":
                self.const()
            elif kw == "uniform":
                self.uniform()
            elif kw == "texture":
                self.texture()
            elif kw == "fn":
                self.fn()
            elif kw in ("vertex", "fragment"):
                self.stage()
            elif kw == "pipeline":
                self.pipeline()
            else:
                self.err(f"expected a declaration (module, const, uniform, texture, fn, vertex, fragment, pipeline), found {tok.text!r}")
        return m

    def const(self):
        self.i += 1
        name = self.decl_name("const")
        self.expect(":")
        ty = self.type()
        self.expect("=")
        expr = []
        while True:
            tok = self.next()
            if tok.text == ";":
                break
            expr.append(tok)
        if not expr:
            self.err("const needs a value", name)
        self.mod.consts.append(Const(name.text, ty, expr, name.line))
        self.mod.order.append(("const", name.text))

    def uniform(self):
        self.i += 1
        name = self.decl_name("uniform block")
        self.expect("{")
        fields = []
        while not self.accept("}"):
            f = self.decl_name("field")
            self.expect(":")
            ty = self.type()
            std140(ty)
            fields.append((f.text, ty))
            if not self.accept(";"):
                self.accept(",")
        if not fields:
            self.err("uniform block needs at least one field", name)
        self.mod.uniforms.append(Uniform(name.text, fields, name.line))
        self.mod.order.append(("uniform", name.text))

    def texture(self):
        self.i += 1
        name = self.decl_name("texture")
        self.expect(";")
        self.mod.textures.append(Texture(name.text, name.line))
        self.mod.order.append(("texture", name.text))

    def params(self, stage=False):
        self.expect("(")
        out = []
        while not self.accept(")"):
            n = self.decl_name("parameter")
            self.expect(":")
            ty = self.type()
            if stage and ty == "bool":
                self.err("bool cannot cross a shader stage boundary; use u32 or f32", n)
            out.append(Param(n.text, ty, n.line))
            if not self.accept(","):
                self.expect(")")
                break
        return out

    def fn(self):
        self.i += 1
        name = self.decl_name("function")
        params = self.params()
        ret = None
        if self.accept("->"):
            ret = self.type()
        body = self.block()
        self.mod.fns.append(Fn(name.text, params, ret, body, name.line))
        self.mod.order.append(("fn", name.text))

    def stage(self):
        kind = self.next().text
        name = self.ident("a stage name")
        if name.text in KEYWORDS:
            self.err(f"{name.text!r} is a keyword", name)
        params = self.params(stage=True)
        outputs = []
        if self.accept("->"):
            outputs = self.params(stage=True)
        body = self.block()
        self.mod.stages.append(Stage(kind, name.text, params, outputs, body, name.line))

    def pipeline(self):
        self.i += 1
        name = self.ident("a pipeline name")
        self.expect("{")
        props = {}
        while not self.accept("}"):
            key = self.ident("a pipeline setting")
            self.expect(":")
            val = self.next()
            if val.text in ("-",):
                self.err("pipeline values are plain words", val)
            props[key.text] = (val.text, key.line)
            if not self.accept(";"):
                self.accept(",")
        self.mod.pipelines.append(Pipeline(name.text, props, name.line))


# --------------------------------------------------------------------------
# prelude: built-in declarations, injected only when used
# --------------------------------------------------------------------------

PRELUDE_COMMON = [
    ("PI", "const PI: f32 = 3.14159265359;"),
    ("TAU", "const TAU: f32 = 6.28318530718;"),
    ("saturate", "fn saturate(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }"),
]

PRELUDE_2D = [
    ("Canvas", "uniform Canvas { size: vec2; time: f32; }"),
    ("to_ndc", "fn to_ndc(p: vec2) -> vec2 {\n"
               "    return vec2(p.x / Canvas.size.x * 2.0 - 1.0, 1.0 - p.y / Canvas.size.y * 2.0);\n}"),
]

PRELUDE_3D = [
    ("Scene", "uniform Scene { view: mat4; proj: mat4; cam_pos: vec3; time: f32; }"),
    ("view_proj", "fn view_proj() -> mat4 { return Scene.proj * Scene.view; }"),
    ("lambert", "fn lambert(n: vec3, l: vec3) -> f32 { return max(dot(normalize(n), normalize(l)), 0.0); }"),
]


def apply_prelude(user_mod: Module, user_toks, profile):
    items = PRELUDE_COMMON + (PRELUDE_2D if profile == "2d" else PRELUDE_3D)
    defined = {n for _, n in user_mod.order} | {s.name for s in user_mod.stages}
    used = {t.text for t in user_toks if t.kind == "id"}
    parsed = []
    for name, src in items:
        if name in defined:
            continue
        sub = Parser(lex(src), profile).parse()
        parsed.append((name, sub, {t.text for t in lex(src) if t.kind == "id"}))
    chosen = []
    changed = True
    while changed:
        changed = False
        for name, sub, idents in parsed:
            if name in used and (name, sub) not in [(c[0], c[1]) for c in chosen]:
                chosen.append((name, sub))
                used |= idents
                changed = True
    chosen_names = {n for n, _ in chosen}
    ordered = [sub for name, sub, _ in parsed if name in chosen_names]
    # prelude goes first so its bindings are stable (Canvas / Scene = binding 0)
    new = Module(name=user_mod.name)
    for sub in ordered:
        new.consts += sub.consts
        new.uniforms += sub.uniforms
        new.fns += sub.fns
        new.order += sub.order
    new.consts += user_mod.consts
    new.uniforms += user_mod.uniforms
    new.textures += user_mod.textures
    new.fns += user_mod.fns
    new.stages += user_mod.stages
    new.pipelines += user_mod.pipelines
    new.order += user_mod.order
    return new


# --------------------------------------------------------------------------
# type inference for `let x = expr;`
# --------------------------------------------------------------------------

SAME_AS_FIRST = set(
    """normalize abs sign floor ceil fract sqrt inversesqrt exp exp2 log log2 sin cos tan
    asin acos atan radians degrees pow max min clamp mix mod reflect refract cross
    faceforward round trunc transpose inverse dFdx dFdy fwidth saturate""".split()
)
RETURNS_F32 = {"dot", "length", "distance", "determinant"}
RETURNS_BOOL = {"any", "all"}
BINPREC = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, ">": 4, "<=": 4, ">=": 4,
           "<<": 5, ">>": 5, "+": 6, "-": 6, "*": 7, "/": 7, "%": 7}
SWIZ = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3, "s": 0, "t": 1, "p": 2, "q": 3}


class NoInfer(Exception):
    pass


class TypeInf:
    def __init__(self, toks, env, fns):
        self.t = toks
        self.i = 0
        self.env = env
        self.fns = fns

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def run(self):
        ty = self.expr(0)
        if self.i != len(self.t):
            raise NoInfer
        return ty

    def expr(self, minp):
        left = self.unary()
        while True:
            tok = self.peek()
            if not tok or tok.kind != "op" or tok.text not in BINPREC:
                return left
            p = BINPREC[tok.text]
            if p < minp:
                return left
            self.i += 1
            right = self.expr(p + 1)
            left = self.bin(left, tok.text, right)

    def bin(self, a, op, b):
        if op in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
            return "bool"
        if a == b:
            return a
        if is_scalar(a) and not is_scalar(b):
            return b
        if is_scalar(b) and not is_scalar(a):
            return a
        if is_mat(a) and is_vec(b):
            return b
        if is_vec(a) and is_mat(b):
            return a
        if is_scalar(a) and is_scalar(b):
            return "f32" if "f32" in (a, b) else a
        raise NoInfer

    def unary(self):
        tok = self.peek()
        if tok is None:
            raise NoInfer
        if tok.kind == "op" and tok.text in ("-", "+", "!", "~"):
            self.i += 1
            ty = self.unary()
            return "bool" if tok.text == "!" else ty
        return self.postfix(self.primary())

    def primary(self):
        tok = self.peek()
        self.i += 1
        if tok.kind == "num":
            if tok.text.endswith("u"):
                return "u32"
            return "f32" if re.search(r"[.eE]", tok.text) else "i32"
        if tok.text == "(" and tok.kind == "op":
            ty = self.expr(0)
            self._close(")")
            return ty
        if tok.kind != "id":
            raise NoInfer
        if tok.text in ("true", "false"):
            return "bool"
        nxt = self.peek()
        if nxt and nxt.text == "(":
            self.i += 1
            args = []
            if not (self.peek() and self.peek().text == ")"):
                while True:
                    args.append(self.expr(0))
                    if self.peek() and self.peek().text == ",":
                        self.i += 1
                        continue
                    break
            self._close(")")
            return self.call(tok.text, args)
        if tok.text in self.env:
            return self.env[tok.text]
        raise NoInfer

    def _close(self, text):
        tok = self.peek()
        if not tok or tok.text != text:
            raise NoInfer
        self.i += 1

    def call(self, name, args):
        if name in TYPES:
            return name
        if name in self.fns:
            ret = self.fns[name]
            if ret is None:
                raise NoInfer
            return ret
        if name in ("sample", "texture"):
            return "vec4"
        if name in RETURNS_F32:
            return "f32"
        if name in RETURNS_BOOL:
            return "bool"
        if name == "step" and len(args) == 2:
            return args[1]
        if name == "smoothstep" and len(args) == 3:
            return args[2]
        if name in SAME_AS_FIRST and args:
            return args[0]
        raise NoInfer

    def postfix(self, ty):
        while True:
            tok = self.peek()
            if tok and tok.text == "." and tok.kind == "op":
                self.i += 1
                f = self.peek()
                self.i += 1
                if f is None or f.kind != "id":
                    raise NoInfer
                if isinstance(ty, dict):  # uniform block instance
                    if f.text not in ty:
                        raise NoInfer
                    ty = ty[f.text]
                elif is_vec(ty) and all(c in SWIZ for c in f.text) and 1 <= len(f.text) <= 4:
                    ty = vec_of(vec_base(ty), len(f.text))
                else:
                    raise NoInfer
            elif tok and tok.text == "[" and tok.kind == "op":
                self.i += 1
                self.expr(0)
                self._close("]")
                if isinstance(ty, str) and is_mat(ty):
                    ty = f"vec{ty[3]}"
                elif isinstance(ty, str) and is_vec(ty):
                    ty = vec_base(ty)
                else:
                    raise NoInfer
            else:
                if not isinstance(ty, str):
                    raise NoInfer
                return ty


# --------------------------------------------------------------------------
# body translation (Vu4ka -> GLSL)
# --------------------------------------------------------------------------

IDENT_MAP = {
    "f32": "float", "i32": "int", "u32": "uint",
    "position": "gl_Position", "frag_coord": "gl_FragCoord",
    "vertex_index": "gl_VertexIndex", "instance_index": "gl_InstanceIndex",
    "front_facing": "gl_FrontFacing", "sample": "texture",
}


class Translator:
    def __init__(self, mod: Module, profile, stage_kind, env, fnrets, src_toks=None):
        self.mod = mod
        self.profile = profile
        self.kind = stage_kind  # vertex | fragment | fn
        self.env = dict(env)
        self.fnrets = fnrets

    # ---- token emission -------------------------------------------------
    def map_tok(self, t: Tok):
        if t.kind == "id":
            if t.text in IDENT_MAP:
                return IDENT_MAP[t.text]
            if t.text.startswith("gl_"):
                raise VkaError("identifiers starting with 'gl_' are reserved", t.line, t.col)
            if t.text == "as":
                raise VkaError("'as' casts are not supported yet; use a constructor like f32(x)", t.line, t.col)
        return t.text

    def emit(self, toks):
        out = []
        for k, t in enumerate(toks):
            s = self.map_tok(t)
            if k and t.sp:
                out.append(" ")
            out.append(s)
        return "".join(out)

    # ---- statements -----------------------------------------------------
    def block(self, toks, depth):
        lines = []
        i = 0
        n = len(toks)
        pad = "    " * depth

        def find_header_end(start):
            d = 0
            j = start
            while j < n:
                x = toks[j].text
                if toks[j].kind == "op":
                    if x in "([":
                        d += 1
                    elif x in ")]":
                        d -= 1
                    elif x == "{" and d == 0:
                        return j
                j += 1
            t = toks[start]
            raise VkaError("expected '{' after condition", t.line, t.col)

        def find_close(open_idx):
            d = 0
            j = open_idx
            while j < n:
                if toks[j].kind == "op":
                    if toks[j].text == "{":
                        d += 1
                    elif toks[j].text == "}":
                        d -= 1
                        if d == 0:
                            return j
                j += 1
            t = toks[open_idx]
            raise VkaError("missing closing '}'", t.line, t.col)

        def find_semi(start):
            d = 0
            j = start
            while j < n:
                if toks[j].kind == "op":
                    x = toks[j].text
                    if x in "([{":
                        d += 1
                    elif x in ")]}":
                        d -= 1
                    elif x == ";" and d == 0:
                        return j
                j += 1
            t = toks[start]
            raise VkaError("missing ';' at end of statement", t.line, t.col)

        while i < n:
            t = toks[i]
            word = t.text if t.kind == "id" else None

            if word in ("let", "var"):
                end = find_semi(i)
                lines.append(pad + self.decl(toks[i:end]) + ";")
                i = end + 1

            elif word in ("if", "while") or (word == "else" and i + 1 < n and toks[i + 1].text == "if"):
                prefix = ""
                if word == "else":
                    prefix = "else "
                    i += 1
                    word = "if"
                h = find_header_end(i + 1)
                cond = toks[i + 1:h]
                if not cond:
                    raise VkaError(f"{word} needs a condition", toks[i].line, toks[i].col)
                c = find_close(h)
                lines.append(f"{pad}{prefix}{word} ({self.emit(cond)}) {{")
                lines += self.block(toks[h + 1:c], depth + 1)
                lines.append(pad + "}")
                i = c + 1

            elif word == "else":
                if i + 1 >= n or toks[i + 1].text != "{":
                    raise VkaError("expected '{' or 'if' after else", t.line, t.col)
                c = find_close(i + 1)
                lines.append(pad + "else {")
                lines += self.block(toks[i + 2:c], depth + 1)
                lines.append(pad + "}")
                i = c + 1

            elif word == "loop":
                if i + 1 >= n or toks[i + 1].text != "{":
                    raise VkaError("expected '{' after loop", t.line, t.col)
                c = find_close(i + 1)
                lines.append(pad + "while (true) {")
                lines += self.block(toks[i + 2:c], depth + 1)
                lines.append(pad + "}")
                i = c + 1

            elif word == "for":
                h = find_header_end(i + 1)
                head = toks[i + 1:h]
                if len(head) < 4 or head[0].kind != "id" or head[1].text != "in":
                    raise VkaError("for loops look like: for i in 0..n { ... }", t.line, t.col)
                var = head[0].text
                rng = head[2:]
                split = None
                inclusive = False
                d = 0
                for k, x in enumerate(rng):
                    if x.kind == "op":
                        if x.text in "([":
                            d += 1
                        elif x.text in ")]":
                            d -= 1
                        elif x.text in ("..", "..=") and d == 0:
                            split = k
                            inclusive = x.text == "..="
                            break
                if split is None or split == 0 or split == len(rng) - 1:
                    raise VkaError("for loops need a range like 0..n", t.line, t.col)
                a, b = rng[:split], rng[split + 1:]
                cmp_ = "<=" if inclusive else "<"
                c = find_close(h)
                self.env[var] = "i32"
                lines.append(
                    f"{pad}for (int {var} = {self.emit(a)}; {var} {cmp_} {self.emit(b)}; {var}++) {{"
                )
                lines += self.block(toks[h + 1:c], depth + 1)
                lines.append(pad + "}")
                i = c + 1

            elif t.text == "{" and t.kind == "op":
                c = find_close(i)
                lines.append(pad + "{")
                lines += self.block(toks[i + 1:c], depth + 1)
                lines.append(pad + "}")
                i = c + 1

            else:
                end = find_semi(i)
                stmt = toks[i:end]
                if (self.kind == "vertex" and self.profile == "2d" and len(stmt) >= 3
                        and stmt[0].text == "position" and stmt[1].text == "="):
                    lines.append(f"{pad}gl_Position = vec4({self.emit(stmt[2:])}, 0.0, 1.0);")
                elif word == "return" and len(stmt) > 1 and self.kind != "fn":
                    raise VkaError("stages cannot return a value; assign to the output names instead", t.line, t.col)
                else:
                    lines.append(pad + self.emit(stmt) + ";")
                i = end + 1
        return lines

    def decl(self, stmt):
        mutable = stmt[0].text == "var"
        if len(stmt) < 2 or stmt[1].kind != "id":
            raise VkaError(f"expected a name after {stmt[0].text}", stmt[0].line, stmt[0].col)
        name = stmt[1]
        why = bad_name(name.text)
        if why:
            raise VkaError(f"{name.text!r} {why} and cannot be used as a variable name", name.line, name.col)
        j = 2
        ty = None
        if j < len(stmt) and stmt[j].text == ":":
            if j + 1 >= len(stmt) or stmt[j + 1].text not in TYPES:
                bad = stmt[j + 1].text if j + 1 < len(stmt) else "nothing"
                raise VkaError(f"unknown type {bad!r}", stmt[min(j + 1, len(stmt) - 1)].line, stmt[min(j + 1, len(stmt) - 1)].col)
            ty = stmt[j + 1].text
            j += 2
        if j < len(stmt) and stmt[j].text == "=":
            expr = stmt[j + 1:]
            if not expr:
                raise VkaError("missing value after '='", stmt[j].line, stmt[j].col)
            if ty is None:
                try:
                    ty = TypeInf(expr, self.env, self.fnrets).run()
                except NoInfer:
                    ty = None
                if ty not in TYPES:
                    raise VkaError(
                        f"cannot infer the type of '{name.text}'; write `{stmt[0].text} {name.text}: <type> = ...`",
                        name.line, name.col)
            self.env[name.text] = ty
            q = "" if mutable else "const "
            return f"{q}{glsl_type(ty)} {name.text} = {self.emit(expr)}"
        if j < len(stmt):
            raise VkaError("expected '=' or end of statement", stmt[j].line, stmt[j].col)
        if ty is None:
            raise VkaError(f"'{name.text}' needs a type or a value", name.line, name.col)
        if not mutable:
            raise VkaError(f"`let {name.text}` needs a value; use `var` for an uninitialised variable", name.line, name.col)
        self.env[name.text] = ty
        return f"{glsl_type(ty)} {name.text}"


# --------------------------------------------------------------------------
# semantic checks and code generation
# --------------------------------------------------------------------------

PIPELINE_KEYS = {
    "vertex", "fragment", "depth", "cull", "blend", "topology",
}
PIPELINE_ENUMS = {
    "cull": ("none", "back", "front"),
    "blend": ("none", "alpha", "additive"),
    "topology": ("triangles", "strip", "lines", "points"),
    "depth": ("true", "false"),
}
TOPOLOGY_VK = {"triangles": "TRIANGLE_LIST", "strip": "TRIANGLE_STRIP", "lines": "LINE_LIST", "points": "POINT_LIST"}


def idents(toks):
    return {t.text for t in toks if t.kind == "id"}


class Compiler:
    def __init__(self, src, filename="<input>", profile=None):
        self.src = src
        self.filename = filename
        if profile is None:
            ext = os.path.splitext(filename)[1].lower()
            profile = {".vka2": "2d", ".vkal": "3d"}.get(ext)
            if profile is None:
                raise VkaError(f"unknown file extension {ext!r}: use .vka2 (2D) or .vkal (3D), or pass --profile 2d|3d")
        self.profile = profile
        toks = lex(src)
        user = Parser(toks, profile).parse()
        self.toks = toks
        self.mod = apply_prelude(user, toks, profile)
        self.analyze()

    # ---- analysis ---------------------------------------------------------
    def analyze(self):
        m = self.mod
        seen = {}
        for kind, name in m.order:
            if name in seen:
                raise VkaError(f"{name!r} is declared twice ({seen[name]} and {kind})")
            seen[name] = kind
        stage_names = {}
        for s in m.stages:
            if s.name in stage_names:
                raise VkaError(f"stage {s.name!r} is declared twice", s.line, 1)
            stage_names[s.name] = s
        self.stage_by_name = stage_names
        self.fnrets = {f.name: f.ret for f in m.fns}
        self.fn_by_name = {f.name: f for f in m.fns}
        self.const_by_name = {c.name: c for c in m.consts}
        self.uniform_by_name = {u.name: u for u in m.uniforms}
        self.texture_names = [t.name for t in m.textures]

        # binding numbers: uniforms and textures in declaration order
        self.bindings = []
        for kind, name in m.order:
            if kind == "uniform":
                u = self.uniform_by_name[name]
                self.bindings.append({"name": name, "kind": "uniform_buffer", "binding": len(self.bindings),
                                      "fields": u.fields})
            elif kind == "texture":
                self.bindings.append({"name": name, "kind": "texture", "binding": len(self.bindings)})
        self.binding_by_name = {b["name"]: b for b in self.bindings}

        # std140 layout of each uniform block
        self.layouts = {}
        for u in m.uniforms:
            off = 0
            fields = []
            for fname, fty in u.fields:
                size, align = std140(fty)
                off = (off + align - 1) // align * align
                fields.append({"name": fname, "type": fty, "offset": off, "size": size})
                off += size
            total = (off + 15) // 16 * 16
            self.layouts[u.name] = {"size": total, "fields": fields}

        # dependency graph for fns / consts (for ordering + dead code removal)
        names = set(self.fn_by_name) | set(self.const_by_name)
        self.deps = {}
        for f in m.fns:
            self.deps[f.name] = idents(f.body) & names - {f.name}
            if f.name in idents(f.body):
                raise VkaError(f"function {f.name!r} calls itself; recursion is not allowed in shaders", f.line, 1)
        for c in m.consts:
            self.deps[c.name] = idents(c.expr) & names

        self.check_pipelines()

    def check_pipelines(self):
        m = self.mod
        if not m.pipelines:
            return
        seen = set()
        for p in m.pipelines:
            if p.name in seen:
                raise VkaError(f"pipeline {p.name!r} is declared twice", p.line, 1)
            seen.add(p.name)
            for key, (val, line) in p.props.items():
                if key not in PIPELINE_KEYS:
                    raise VkaError(f"unknown pipeline setting {key!r} in {p.name} (valid: {', '.join(sorted(PIPELINE_KEYS))})", line, 1)
                if key in PIPELINE_ENUMS and val not in PIPELINE_ENUMS[key]:
                    raise VkaError(f"{key} must be one of {', '.join(PIPELINE_ENUMS[key])}, not {val!r}", line, 1)
                if self.profile == "2d" and key in ("depth", "cull"):
                    raise VkaError(f"'{key}' is a 3D setting; it is not available in 2D (.vka2)", line, 1)
            for key in ("vertex", "fragment"):
                if key not in p.props:
                    raise VkaError(f"pipeline {p.name!r} needs a '{key}:' stage", p.line, 1)
                sname, line = p.props[key]
                st = self.stage_by_name.get(sname)
                if st is None:
                    raise VkaError(f"pipeline {p.name!r}: no {key} stage named {sname!r}", line, 1)
                if st.kind != key:
                    raise VkaError(f"pipeline {p.name!r}: {sname!r} is a {st.kind} stage, not a {key} stage", line, 1)
            vs = self.stage_by_name[p.props["vertex"][0]]
            fs = self.stage_by_name[p.props["fragment"][0]]
            if len(vs.outputs) != len(fs.params):
                raise VkaError(
                    f"pipeline {p.name!r}: vertex stage {vs.name!r} outputs {len(vs.outputs)} value(s) "
                    f"but fragment stage {fs.name!r} takes {len(fs.params)}", p.line, 1)
            for k, (o, i) in enumerate(zip(vs.outputs, fs.params)):
                if o.type != i.type:
                    raise VkaError(
                        f"pipeline {p.name!r}: varying #{k} is {o.type} in {vs.name!r} ({o.name}) "
                        f"but {i.type} in {fs.name!r} ({i.name})", p.line, 1)

    # ---- reachability -------------------------------------------------------
    def reachable(self, stage):
        used = idents(stage.body)
        fn_used = set()
        todo = [n for n in used if n in self.deps]
        while todo:
            n = todo.pop()
            if n in fn_used:
                continue
            fn_used.add(n)
            for d in self.deps.get(n, ()):
                todo.append(d)
        for n in fn_used:
            if n in self.fn_by_name:
                used |= idents(self.fn_by_name[n].body)
            if n in self.const_by_name:
                used |= idents(self.const_by_name[n].expr)
        used |= fn_used
        return used, fn_used

    def ordered_decls(self, fn_used):
        out = []
        done = set()

        def visit(n):
            if n in done:
                return
            done.add(n)
            for d in sorted(self.deps.get(n, ()), key=lambda x: [k for _, k in self.mod.order].index(x)):
                visit(d)
            out.append(n)

        for _, name in self.mod.order:
            if name in fn_used:
                visit(name)
        return out

    # ---- GLSL -------------------------------------------------------------
    def env_for(self):
        env = {}
        for u in self.mod.uniforms:
            env[u.name] = dict(u.fields)
        for c in self.mod.consts:
            env[c.name] = c.type
        for t in self.mod.textures:
            env[t.name] = "texture"
        return env

    def gen_glsl(self, stage: Stage):
        used, fn_used = self.reachable(stage)
        lines = [
            "#version 450",
            f"// Generated by vkac {VERSION} from {os.path.basename(self.filename)}"
            f" (module {self.mod.name}, {self.profile.upper()} profile).",
            f"// {stage.kind} stage '{stage.name}'. Do not edit; edit the Vu4ka source instead.",
            "",
        ]
        # stage interface
        for k, p in enumerate(stage.params):
            if stage.kind == "vertex":
                lines.append(f"layout(location = {k}) in {glsl_type(p.type)} {p.name};")
            else:
                flat = "flat " if is_int_type(p.type) else ""
                lines.append(f"layout(location = {k}) {flat}in {glsl_type(p.type)} {p.name};")
        for k, p in enumerate(stage.outputs):
            flat = ""
            if stage.kind == "vertex" and is_int_type(p.type):
                flat = "flat "
            lines.append(f"layout(location = {k}) {flat}out {glsl_type(p.type)} {p.name};")
        if stage.params or stage.outputs:
            lines.append("")
        # resources
        for b in self.bindings:
            if b["name"] not in used:
                continue
            if b["kind"] == "uniform_buffer":
                lines.append(f"layout(std140, set = 0, binding = {b['binding']}) uniform {b['name']}_UBO {{")
                for fname, fty in b["fields"]:
                    lines.append(f"    {glsl_type(fty)} {fname};")
                lines.append(f"}} {b['name']};")
            else:
                lines.append(f"layout(set = 0, binding = {b['binding']}) uniform sampler2D {b['name']};")
        if any(b["name"] in used for b in self.bindings):
            lines.append("")
        # consts and helper fns
        base_env = self.env_for()
        for name in self.ordered_decls(fn_used):
            if name in self.const_by_name:
                c = self.const_by_name[name]
                tr = Translator(self.mod, self.profile, "fn", base_env, self.fnrets)
                lines.append(f"const {glsl_type(c.type)} {c.name} = {tr.emit(c.expr)};")
            else:
                f = self.fn_by_name[name]
                env = dict(base_env)
                for p in f.params:
                    env[p.name] = p.type
                tr = Translator(self.mod, self.profile, "fn", env, self.fnrets)
                if lines[-1] != "":
                    lines.append("")
                ret = glsl_type(f.ret) if f.ret else "void"
                sig = ", ".join(f"{glsl_type(p.type)} {p.name}" for p in f.params)
                lines.append(f"{ret} {f.name}({sig}) {{")
                lines += tr.block(f.body, 1)
                lines.append("}")
                lines.append("")
        # entry point
        env = dict(base_env)
        for p in stage.params + stage.outputs:
            env[p.name] = p.type
        tr = Translator(self.mod, self.profile, stage.kind, env, self.fnrets)
        if lines[-1] != "":
            lines.append("")
        lines.append("void main() {")
        lines += tr.block(stage.body, 1)
        lines.append("}")
        return "\n".join(lines).replace("\n\n\n", "\n\n") + "\n"

    # ---- manifest -----------------------------------------------------------
    def vertex_layout(self, vs):
        attrs = []
        off = 0
        for k, p in enumerate(vs.params):
            fmt_name, fmt_num = vk_format(p.type)
            attrs.append({"location": k, "name": p.name, "type": p.type, "format": f"VK_FORMAT_{fmt_name}",
                          "format_id": fmt_num, "offset": off})
            off += attr_size(p.type)
        return attrs, off

    def pipeline_files(self, p):
        return {k: f"{self.mod.name}.{p.props[k][0]}.{'vert' if k == 'vertex' else 'frag'}"
                for k in ("vertex", "fragment")}

    def manifest(self):
        res = []
        for b in self.bindings:
            r = {"name": b["name"], "kind": b["kind"], "set": 0, "binding": b["binding"]}
            if b["kind"] == "uniform_buffer":
                r["size"] = self.layouts[b["name"]]["size"]
                r["fields"] = self.layouts[b["name"]]["fields"]
            res.append(r)
        pipes = []
        for p in self.mod.pipelines:
            vs = self.stage_by_name[p.props["vertex"][0]]
            fs = self.stage_by_name[p.props["fragment"][0]]
            attrs, stride = self.vertex_layout(vs)
            stages_by_binding = {}
            for st in (vs, fs):
                used, _ = self.reachable(st)
                for b in self.bindings:
                    if b["name"] in used:
                        stages_by_binding.setdefault(b["binding"], []).append(st.kind)
            default = {
                "depth": "true" if self.profile == "3d" else "false",
                "cull": "back" if self.profile == "3d" else "none",
                "blend": "alpha" if self.profile == "2d" else "none",
                "topology": "triangles",
            }
            st = {k: p.props.get(k, (default[k], 0))[0] for k in default}
            pipes.append({
                "name": p.name,
                "shaders": self.pipeline_files(p),
                "vertex_stride": stride,
                "vertex_attributes": attrs,
                "bindings": [{"binding": bd, "stages": sg} for bd, sg in sorted(stages_by_binding.items())],
                "depth_test": st["depth"] == "true",
                "cull_mode": st["cull"],
                "blend": st["blend"],
                "topology": st["topology"],
                "outputs": [{"location": k, "name": o.name, "type": o.type} for k, o in enumerate(fs.outputs)],
            })
        return {"vu4ka": VERSION, "module": self.mod.name, "profile": self.profile,
                "resources": res, "pipelines": pipes}

    # ---- C header -----------------------------------------------------------
    def c_header(self):
        mod = re.sub(r"\W", "_", self.mod.name)
        MOD = mod.upper()
        o = [
            f"/* Generated by vkac {VERSION} from {os.path.basename(self.filename)}. Do not edit. */",
            f"#ifndef VKA_{MOD}_H",
            f"#define VKA_{MOD}_H",
            "#include <stdint.h>",
            "",
            "#ifndef VKA_ATTR_DEFINED",
            "#define VKA_ATTR_DEFINED",
            "typedef struct vka_attr { uint32_t location, format, offset; } vka_attr;",
            "#endif",
            "",
        ]
        cty = {"f32": "float", "i32": "int32_t", "u32": "uint32_t"}
        for u in self.mod.uniforms:
            lay = self.layouts[u.name]
            if not any(u.name in idents(s.body) or u.name in self.reachable(s)[0] for s in self.mod.stages):
                continue
            o.append(f"/* std140 uniform block '{u.name}' -> set 0, binding {self.binding_by_name[u.name]['binding']} */")
            o.append(f"typedef struct vka_{mod}_{u.name} {{")
            cur = 0
            pad_n = 0
            for f in lay["fields"]:
                if f["offset"] > cur:
                    o.append(f"    float _pad{pad_n}[{(f['offset'] - cur) // 4}];")
                    pad_n += 1
                t = f["type"]
                if is_scalar(t):
                    o.append(f"    {cty.get(t, 'uint32_t')} {f['name']};")
                elif is_vec(t):
                    o.append(f"    {cty[vec_base(t)]} {f['name']}[{VEC_LEN[t]}];")
                else:
                    n = int(t[3])
                    o.append(f"    float {f['name']}[{n * 4}]; /* {t}, column-major, columns padded to 16 bytes */")
                cur = f["offset"] + f["size"]
                if is_vec(t) and VEC_LEN[t] == 3:
                    # vec3 occupies 12 bytes; the next member may start inside the 16-byte slot
                    pass
            if lay["size"] > cur:
                o.append(f"    float _pad{pad_n}[{(lay['size'] - cur) // 4}];")
            o.append(f"}} vka_{mod}_{u.name};")
            o.append(f"_Static_assert(sizeof(vka_{mod}_{u.name}) == {lay['size']}, \"std140 size mismatch\");")
            o.append("")
        for b in self.bindings:
            o.append(f"#define VKA_{MOD}_BINDING_{b['name'].upper()} {b['binding']}")
        o.append("")
        for p in self.mod.pipelines:
            vs = self.stage_by_name[p.props["vertex"][0]]
            attrs, stride = self.vertex_layout(vs)
            P = f"VKA_{MOD}_{p.name.upper()}"
            files = self.pipeline_files(p)
            o.append(f"/* pipeline {p.name} */")
            o.append(f"#define {P}_VERT \"{files['vertex']}.spv\"")
            o.append(f"#define {P}_FRAG \"{files['fragment']}.spv\"")
            o.append(f"#define {P}_STRIDE {stride}")
            o.append(f"#define {P}_ATTR_COUNT {len(attrs)}")
            o.append(f"#define {P}_TOPOLOGY VK_PRIMITIVE_TOPOLOGY_{TOPOLOGY_VK[p.props.get('topology', ('triangles', 0))[0]]}")
            if attrs:
                o.append(f"static const vka_attr {P}_ATTRS[{len(attrs)}] = {{")
                for a in attrs:
                    o.append(f"    {{ {a['location']}, {a['format_id']}, {a['offset']} }}, /* {a['name']}: {a['format']} */")
                o.append("};")
            o.append("")
        o.append("#endif")
        return "\n".join(o) + "\n"

    # ---- build ----------------------------------------------------------------
    def build_files(self):
        """Return {filename: text} for everything vkac can emit."""
        out = {}
        done = set()
        for p in self.mod.pipelines:
            for key in ("vertex", "fragment"):
                sname = p.props[key][0]
                if sname in done:
                    continue
                done.add(sname)
                st = self.stage_by_name[sname]
                ext = "vert" if st.kind == "vertex" else "frag"
                out[f"{self.mod.name}.{sname}.{ext}"] = self.gen_glsl(st)
        # stages not referenced by a pipeline are still compiled (so errors show up)
        for st in self.mod.stages:
            if st.name not in done:
                ext = "vert" if st.kind == "vertex" else "frag"
                out[f"{self.mod.name}.{st.name}.{ext}"] = self.gen_glsl(st)
        out[f"{self.mod.name}.json"] = json.dumps(self.manifest(), indent=2) + "\n"
        out[f"{self.mod.name}.h"] = self.c_header()
        return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

TEMPLATE_2D = """module {name};

// A 2D triangle in pixel coordinates. `position` takes a vec2 in 2D files.
// Canvas.size is filled in by your engine each frame (see docs/SPEC.md).

vertex tri_vs(pos: vec2, col: vec3) -> (v_col: vec3) {{
    position = to_ndc(pos);
    v_col = col;
}}

fragment tri_fs(v_col: vec3) -> (color: vec4) {{
    color = vec4(v_col, 1.0);
}}

pipeline Triangle {{
    vertex: tri_vs;
    fragment: tri_fs;
    blend: alpha;
}}
"""

TEMPLATE_3D = """module {name};

// A 3D mesh with simple lighting. `Scene` (view, proj, cam_pos, time) is built in.

uniform Model {{ world: mat4; }}

vertex mesh_vs(pos: vec3, normal: vec3) -> (v_n: vec3) {{
    v_n = mat3(Model.world) * normal;
    position = view_proj() * Model.world * vec4(pos, 1.0);
}}

fragment mesh_fs(v_n: vec3) -> (color: vec4) {{
    let l = lambert(v_n, vec3(0.4, 1.0, 0.3));
    color = vec4(vec3(0.2 + 0.8 * l), 1.0);
}}

pipeline Mesh {{
    vertex: mesh_vs;
    fragment: mesh_fs;
    depth: true;
    cull: back;
}}
"""


def format_error(e: VkaError, src, filename):
    head = f"{filename}:{e.line}:{e.col}: error: {e.msg}" if e.line else f"{filename}: error: {e.msg}"
    if e.line:
        lines = src.splitlines()
        if 0 < e.line <= len(lines):
            text = lines[e.line - 1]
            return f"{head}\n    {text}\n    {' ' * max(e.col - 1, 0)}^"
    return head


def compile_file(path, profile=None):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    try:
        return Compiler(src, path, profile), src
    except VkaError as e:
        print(format_error(e, src, path), file=sys.stderr)
        raise SystemExit(1)


def cmd_check(args):
    ok = True
    for path in args.files:
        c, _ = compile_file(path, args.profile)
        try:
            c.build_files()
        except VkaError as e:
            with open(path, encoding="utf-8") as fh:
                print(format_error(e, fh.read(), path), file=sys.stderr)
            ok = False
            continue
        print(f"{path}: ok ({c.profile.upper()}, {len(c.mod.stages)} stage(s), {len(c.mod.pipelines)} pipeline(s))")
    return 0 if ok else 1


def cmd_build(args):
    status = 0
    for path in args.files:
        c, src = compile_file(path, args.profile)
        try:
            files = c.build_files()
        except VkaError as e:
            print(format_error(e, src, path), file=sys.stderr)
            status = 1
            continue
        os.makedirs(args.out, exist_ok=True)
        emit = set(args.emit.split(","))
        written = []
        for name, text in files.items():
            ext = name.rsplit(".", 1)[-1]
            kind = "glsl" if ext in ("vert", "frag") else ext
            if kind not in emit:
                continue
            with open(os.path.join(args.out, name), "w", encoding="utf-8") as fh:
                fh.write(text)
            written.append(name)
        if args.spv:
            tool = shutil.which("glslangValidator") or shutil.which("glslc")
            if not tool:
                print("note: --spv needs glslangValidator or glslc (Termux: pkg install glslang)", file=sys.stderr)
                status = status or 2
            else:
                for name in [n for n in written if n.endswith((".vert", ".frag"))]:
                    src_path = os.path.join(args.out, name)
                    dst = src_path + ".spv"
                    if os.path.basename(tool) == "glslc":
                        cmd = [tool, "--target-env=vulkan1.0", src_path, "-o", dst]
                    else:
                        cmd = [tool, "-V", src_path, "-o", dst]
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    if r.returncode:
                        print(f"{name}: GLSL validation failed\n{r.stdout}{r.stderr}", file=sys.stderr)
                        status = 1
                    else:
                        written.append(name + ".spv")
        print(f"{path} -> {args.out}/")
        for w in written:
            print(f"  {w}")
    return status


def cmd_new(args):
    ext = {"2d": ".vka2", "3d": ".vkal"}[args.kind]
    path = args.name if args.name.endswith(ext) else args.name + ext
    name = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    if os.path.exists(path):
        print(f"{path} already exists", file=sys.stderr)
        return 1
    with open(path, "w", encoding="utf-8") as fh:
        fh.write((TEMPLATE_2D if args.kind == "2d" else TEMPLATE_3D).format(name=name))
    print(f"created {path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vkac", description="Vu4ka compiler (.vka2 = 2D, .vkal = 3D)")
    ap.add_argument("--version", action="version", version=f"vkac {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="parse and type-check files")
    p.add_argument("files", nargs="+")
    p.add_argument("--profile", choices=["2d", "3d"])
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("build", help="compile to GLSL / JSON / C header (/ SPIR-V)")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--out", default="build")
    p.add_argument("--emit", default="glsl,json,h", help="comma list of: glsl,json,h (default: all)")
    p.add_argument("--spv", action="store_true", help="also produce SPIR-V (needs glslangValidator or glslc)")
    p.add_argument("--profile", choices=["2d", "3d"])
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("new", help="create a starter file")
    p.add_argument("kind", choices=["2d", "3d"])
    p.add_argument("name")
    p.set_defaults(fn=cmd_new)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
