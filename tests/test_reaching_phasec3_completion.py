"""A partial report cannot be labeled complete."""
import unittest
from src.scripts.audit_reaching_phasec3_completion import report_structure


class CompletionContracts(unittest.TestCase):
    def complete(self):
        return '\n'.join([f'## {index}. Section' for index in range(1,15)]+
            [f'### Q{index:02d} Answer' for index in range(1,41)])

    def test_requires_all_ordered_sections_and_answers(self):
        self.assertEqual(report_structure(self.complete())['direct_answers'],40)
        for text in (self.complete().replace('### Q40','### Missing'),
                     self.complete().replace('## 14.','## 15.'),self.complete()+'\nTODO'):
            with self.assertRaises(ValueError):
                report_structure(text)


if __name__=='__main__':
    unittest.main()
