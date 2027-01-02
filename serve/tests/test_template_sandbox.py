"""The chat template's sandbox reads fields quickly and still refuses what jinja2's own refuses."""
import re
import unittest
import unittest.mock

from jinja2.exceptions import SecurityError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.frontend import _Sandbox

CASES = (
    "{{ m.role }}|{{ m.absent is defined }}|{{ m.absent }}|{{ m._call_id }}|{{ m.items }}",
    "{% for k, v in m.items() %}{{ k }}={{ v }};{% endfor %}{{ m['items'] }}",
    "{% for x in l %}{{ loop.index0 }}{{ loop.first }}{{ loop.previtem }}{{ loop.absent is defined }}{% endfor %}",
    "{% set ns = namespace(n=1) %}{% set ns.n = ns.n + 1 %}{{ ns.n }}{{ ns.absent is defined }}{{ m.role.upper() }}",
    "{{ m.__class__ is defined }}{{ m.role.__class__ is defined }}{{ l.__len__ is defined }}",
    "{{ m.absent.deeper }}", "{{ m.__class__.__mro__ }}", "{{ m.update({'a': 1}) }}", "{{ l.append(1) }}", "{{ m.pop('role') }}",
    "{{ '{0.__class__}'.format(m) }}",
)


class TemplateSandbox(unittest.TestCase):
    def outcome(self, kind, source):
        m, l = {"role": "user", "_call_id": "c1", "items": "data", "__class__": "own"}, [1, 2]
        try:
            text = kind().from_string(source).render(m=m, l=l)
        except Exception as e:
            text = (type(e), str(e))
        return re.sub(r"0x[0-9a-f]+", "0x", text) if isinstance(text, str) else text, m, l

    def test_reads_and_refuses_as_jinja2_does(self):
        refused = 0
        for source in CASES:
            with self.subTest(source=source):
                want = self.outcome(ImmutableSandboxedEnvironment, source)
                self.assertEqual(self.outcome(_Sandbox, source), want)
                refused += isinstance(want[0], tuple) and want[0][0] is SecurityError
        self.assertGreaterEqual(refused, 2)

    def test_a_kept_verdict_is_by_type(self):
        env = _Sandbox()
        source = env.from_string("{{ x.append(1) }}")
        class Log:
            def append(self, v):
                return "logged"
        plain = env.from_string("{{ m.role }}{{ m.absent }}")
        with unittest.mock.patch.object(ImmutableSandboxedEnvironment, "getattr", side_effect=AssertionError):
            self.assertEqual(plain.render(m={"role": "user"}), "user")    # a dict's fields never go the long way
        for _ in range(2):
            self.assertEqual(source.render(x=Log()), "logged")
            with self.assertRaises(SecurityError):
                source.render(x=[])
        self.assertEqual((env._safe[Log, "append"], env._safe[list, "append"]), (True, False))


if __name__ == "__main__":
    unittest.main()
