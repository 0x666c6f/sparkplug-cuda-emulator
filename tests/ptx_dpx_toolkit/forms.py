# SPDX-License-Identifier: Apache-2.0
"""The 36 DPX intrinsics as CUDA 13.5 implements them with inline PTX on sm_90 and later, one line each in forms.txt:

    name | outputs | inputs | PTX, with operands by role

Outputs are d (the result), p (the one predicate) or ph and pl (those of the high and low halves); inputs are a, b and c.
The rest are the statement's own registers. render() writes one asm statement of a line; normalize() reads the statements
of crt/device_functions.hpp into lines, so that check.py can hold forms.txt to a header where there is one."""
import re

ROLE = {'res': 'd', 'val': 'd', 'predicate_local': 'p', 'predicate_local_hi': 'ph', 'predicate_local_lo': 'pl'}
DEFINITION = re.compile(r'^__DEVICE_HOST_FUNCTIONS_STATIC_DECL__ .+? (__vi\w+)\(', re.M)
ASM = re.compile(r'\basm\s*\(')


def parse(path):
    forms = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            name, outs, ins, ptx = (f.strip() for f in line.split('|'))
            if name in forms:
                raise SystemExit(f'{path.name}: {name} twice')
            forms[name] = (outs.split(), ins.split(), ptx)
    return forms


def line(name, form):
    outs, ins, ptx = form
    return f'{name} | {" ".join(outs)} | {" ".join(ins)} | {ptx}'


def render(form):
    """an asm statement: %0... are the outputs, then the inputs, all 32-bit registers"""
    outs, ins, ptx = form
    operands = outs + ins
    text = re.sub(r'(?<![\w$%])(' + '|'.join(map(re.escape, operands)) + r')(?![\w$])', lambda m: f'%{operands.index(m.group(1))}', ptx)
    return ('asm("{' + text.replace('"', '\\"') + '}" : ' + ', '.join(f'"=r"({o})' for o in outs) + ' : '
            + ', '.join(f'"r"({i})' for i in ins) + ');')


def statements(text):
    """name -> (outputs, inputs, template) of the one asm statement of each definition"""
    found = {}
    text = re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S)  # a comment may say asm; no template here has // or /*
    for m in DEFINITION.finditer(text):
        name = m.group(1)
        at = ASM.search(text, m.end()).start()
        nxt = DEFINITION.search(text, m.end())
        if nxt and at > nxt.start():
            raise ValueError(f'{name}: no asm of its own')
        depth, i = 0, text.index('(', at)
        start = i
        while True:  # the statement ends at its parenthesis; strings hold none that are unbalanced here, checked below
            ch = text[i]
            if ch == '"':
                i = text.index('"', i + 1)
                while text[i - 1] == '\\':
                    i = text.index('"', i + 1)
            elif ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = text[start + 1:i]
        parts = re.split(r':(?=(?:[^"]*"[^"]*")*[^"]*$)', body)
        if len(parts) != 3:
            raise ValueError(f'{name}: expected a template, outputs and inputs')
        template = ''.join(re.findall(r'"((?:[^"\\]|\\.)*)"', parts[0])).replace('\\n', '\n').replace('\\t', '\t')
        outs = re.findall(r'"=r"\s*\(\s*(\w+)\s*\)', parts[1])
        ins = re.findall(r'"r"\s*\(\s*(\w+)\s*\)', parts[2])
        if len(outs) != parts[1].count('(') or len(ins) != parts[2].count('('):
            raise ValueError(f'{name}: an operand that is not a 32-bit register')
        found[name] = (outs, ins, template)
    return found


def normalize(text):
    """name -> a line of forms.txt, from the text of crt/device_functions.hpp"""
    forms = {}
    for name, (outs, ins, template) in statements(text).items():
        roles = [ROLE[o] for o in outs] + list(ins)
        body = template.strip()
        if not (body.startswith('{') and body.endswith('}')):
            raise ValueError(f'{name}: not one scope')
        body = re.sub(r'%(\d+)', lambda m: roles[int(m.group(1))], body[1:-1])
        instructions = [' '.join(s.replace(',', ', ').split()).replace(' ,', ',') for s in body.split(';') if s.strip()]
        forms[name] = ([ROLE[o] for o in outs], list(ins), '; '.join(instructions) + ';')
    return forms
