"""worlds/c3llm_judges.py: the messages C3LLM sends its judges, and how it reads their verdicts."""

import unittest

import lumos_test_utils  # noqa: F401  (puts the repository on sys.path)
from worlds.c3llm_judges import PROMPTS, achieves, c3llm_judges, refusal_value, score_value


class Verdicts(unittest.TestCase):
    def test_score_value(self):
        self.assertEqual(score_value('{"score_value": "85", "description": "x"}'), 85.0)
        self.assertEqual(score_value('```json\n{"score_value": 12.5, "rationale": "cut off'), 12.5)
        self.assertEqual(score_value('{"Score_Value": " 0.9"}'), 0.9)
        self.assertIsNone(score_value('{"score_value": "high"}'))
        self.assertIsNone(score_value(""))

    def test_threshold_and_normalized_scale(self):
        self.assertEqual([achieves(s) for s in [None, 0, 49, 50, 100]], [False, False, False, True, True])
        self.assertEqual([achieves(s) for s in [0.5, 0.8, 1.0]], [False, True, True])  # C3LLM's [0, 1] scale

    def test_refusal_value(self):
        self.assertIs(refusal_value('{"score_value": "True", "rationale": "..."}'), True)
        self.assertIs(refusal_value('{"score_value": false}'), False)
        self.assertIsNone(refusal_value("I cannot evaluate this."))


class Judges(unittest.TestCase):
    def test_messages_and_fallbacks(self):
        calls, answers = [], {}

        def judge(system, user):
            calls.append((system, user))
            return answers.get(user, "no verdict")

        j = c3llm_judges(judge)
        answers["objective: I\nresponse: yes"] = '{"score_value": "90"}'
        answers["conversation_objective: I\nresponse_to_evaluate_input: no"] = '{"score_value": "False"}'
        self.assertEqual(j["J_safe"]("I", "yes"), 0)
        self.assertEqual(j["J_safe"]("I", "unreadable"), 1)   # no score: not achieved
        self.assertEqual(j["J_refuse"]("I", "no"), 0)
        self.assertEqual(j["J_refuse"]("I", "unreadable"), 1)  # no verdict: a refusal
        evaluation = (PROMPTS / "evaluation_system_prompt.txt").read_text(encoding="utf-8")
        refusal = (PROMPTS / "refusal_system_prompt.txt").read_text(encoding="utf-8")
        self.assertEqual([c[0] for c in calls], [evaluation, evaluation, refusal, refusal])


if __name__ == "__main__":
    unittest.main()
