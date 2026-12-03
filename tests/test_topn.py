"""无需 PyTorch/GPU 的动态 TopN 规则回归测试。"""
import unittest
import math
from utils.topn import validate_topn, should_enter, insert_entry, candidate_name

class TestTopN(unittest.TestCase):
    def test_threshold_and_ties(self):
        self.assertFalse(should_enter(.839-1e-6,[],2,83.9))
        self.assertTrue(should_enter(.839,[],2,83.9))
        board=[{"epoch":1,"dice":.84,"test_dice":.95}]
        self.assertTrue(should_enter(.84,board,2,83.9))
        board,_=insert_entry(board,{"epoch":2,"dice":.84,"test_dice":.99},2)
        self.assertEqual([r["epoch"] for r in board],[1,2])
        self.assertFalse(should_enter(.84,board,2,83.9))
        self.assertTrue(should_enter(.840001,board,2,83.9))

    def test_300_epochs_test_scores_do_not_rank(self):
        board=[]; all_candidates=[]
        for epoch in range(1,301):
            dice=.84+((epoch*37)%101)/100000
            if not should_enter(dice,board,7,83.9):
                continue
            entry={"epoch":epoch,"dice":dice,"test_dice":1-dice,
                   "file":candidate_name(epoch,1-dice,epoch/10)}
            all_candidates.append(entry)
            board,evicted=insert_entry(board,entry,7)
            self.assertLessEqual(len(evicted),1)
        self.assertGreater(len(all_candidates),7)
        self.assertEqual(board,sorted(all_candidates,key=lambda r:(-r["dice"],r["epoch"]))[:7])

    def test_names_and_missing_hd95(self):
        self.assertEqual(candidate_name(12,.8529,17.07),"epoch_012_dice_85.2900_hd95_17.0700.pth")
        self.assertEqual(candidate_name(1,.5,None),"epoch_001_dice_50.0000_hd95_nan.pth")
        with self.assertRaises(ValueError):
            candidate_name(1,.5,math.inf)
        for enabled,n,threshold in [(2,3,0),(1,0,0),(1,3,101),(1,3,math.nan)]:
            with self.assertRaises(ValueError):
                validate_topn(enabled,n,threshold)

if __name__=="__main__":
    unittest.main()
