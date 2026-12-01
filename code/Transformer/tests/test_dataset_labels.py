import unittest
from types import SimpleNamespace

import numpy as np

from data.stock_data_handle import DatasetStock, DatasetStock_PRED


class DatasetLabelTest(unittest.TestCase):
    def setUp(self):
        # Every (day, stock) has its own value. Both targets identify their origin.
        observations = np.arange(20).reshape(10, 2)
        self.stock = SimpleNamespace(
            data_all=np.stack((observations, observations), axis=-1),
            data_close=observations,
            label_all=np.stack((observations + 100, observations + 200)),
            dates=np.arange(len(observations)),
            seq_len=2,
            type_map={"train": 0, "valid": 1, "test": 2},
            pred_type_map={"label_short_term": 0, "label_long_term": 1},
            boarder_start=[1, 4, 7],
            boarder_end=[3, 6, 9],
        )

    def test_prediction_targets_start_on_the_last_feature_date(self):
        for split in self.stock.type_map:
            for target, offset in (("label_short_term", 100), ("label_long_term", 200)):
                data = DatasetStock_PRED(self.stock, split, feature=["close"], pred_type=target)
                for index in range(len(data)):
                    with self.subTest(split=split, target=target, index=index):
                        features, _, label = data[index]
                        np.testing.assert_array_equal(label, features[:, -1, 0] + offset)

    def test_joint_targets_start_on_the_last_feature_date(self):
        for split in self.stock.type_map:
            data = DatasetStock(self.stock, split, feature=["close"])
            for index in range(len(data)):
                with self.subTest(split=split, index=index):
                    _, features, short_label, long_label = data[index]
                    np.testing.assert_array_equal(short_label, features[:, -1, 0] + 100)
                    np.testing.assert_array_equal(long_label, features[:, -1, 0] + 200)


if __name__ == "__main__":
    unittest.main()
