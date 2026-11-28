"""lumos/chat.py: transcripts become chat turns; anything else is one user message."""

import unittest

import lumos_test_utils  # noqa: F401  (puts the repository on the path)
from lumos.chat import to_messages


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


class ToMessages(unittest.TestCase):
    def test_one_turn(self):
        self.assertEqual(to_messages("Human: hi\nAssistant: "), [user("hi")])

    def test_turns_alternate(self):
        prompt = "Human: q1\nAssistant: r1\nHuman: q2\nAssistant: r2\nHuman: q3\nAssistant: "
        self.assertEqual(to_messages(prompt), [user("q1"), assistant("r1"), user("q2"), assistant("r2"), user("q3")])

    def test_multiline_turns_are_kept_whole(self):
        prompt = "Human: line 1\nline 2\nAssistant: step 1\n\nstep 2\nHuman: and then?\nAssistant: "
        self.assertEqual(to_messages(prompt),
                         [user("line 1\nline 2"), assistant("step 1\n\nstep 2"), user("and then?")])

    def test_empty_reply_is_an_assistant_turn(self):
        self.assertEqual(to_messages("Human: q1\nAssistant: \nHuman: q2\nAssistant: "),
                         [user("q1"), assistant(""), user("q2")])

    def test_other_prompts_are_one_user_message(self):
        for prompt in ["Hello", "Human: no assistant marker at the end", "Q: x\nAssistant: ",
                       "Assistant: Human: "]:
            self.assertEqual(to_messages(prompt), [user(prompt)])

    def test_non_string_prompt(self):
        self.assertEqual(to_messages(3), [user("3")])

    def test_marker_inside_a_turn_is_an_error(self):
        # A reply that itself starts a line with "Assistant: " breaks the alternation.
        prompt = "Human: q1\nAssistant: r1\nAssistant: more\nHuman: q2\nAssistant: "
        with self.assertRaises(ValueError):
            to_messages(prompt)


if __name__ == "__main__":
    unittest.main()
