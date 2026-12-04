import unittest
from src.body.models.reaching_decoders import LatentVelocityModel
from src.body.models.reaching_phasec2_aer import AmortizedEncoderAdapter
from src.body.models.reaching_phasec2_aer_extended import build_extended_aer
from src.body.evaluation.reaching_phasec2_aer_costs import aer_flops, operator_assembly_flops


class CostTests(unittest.TestCase):
    def test_weight_merging_moves_rank_cost_to_context(self):
        stats = dict(neural_mean=[0.]*96, neural_std=[1.]*96)
        a = AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None), stats, 'AER2', 8, 6)
        b = AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None), stats, 'AER2', 8, 24)
        self.assertEqual(operator_assembly_flops(a), 2*5*64*96*9)
        self.assertGreater(operator_assembly_flops(b), operator_assembly_flops(a))
        small, large = aer_flops(a, 60, 7944, 8), aer_flops(b, 60, 7944, 8)
        self.assertEqual(small['current_query_multiply_add_flops'], large['current_query_multiply_add_flops'])
        self.assertGreater(large['context_multiply_add_flops'], small['context_multiply_add_flops'])
        full = build_extended_aer(LatentVelocityModel(96, dynamics=None), stats,
                                 dict(location='FullHyper', dof=32209), 32, 32, 128)
        full_cost = aer_flops(full, 60, 7944, 8)
        self.assertEqual(full_cost['current_query_multiply_add_flops'], small['current_query_multiply_add_flops'])
        self.assertGreater(full_cost['context_multiply_add_flops'], large['context_multiply_add_flops'])
        mix = AmortizedEncoderAdapter(LatentVelocityModel(96, dynamics=None), stats, 'AER1', 8, 6)
        self.assertEqual(aer_flops(mix, 60, 7944, 8)['current_query_multiply_add_flops']-
                         small['current_query_multiply_add_flops'], 4*100*96*8)


if __name__ == '__main__':
    unittest.main()
