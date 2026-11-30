"""Critical policy boundary tests. Reviews below are test fixtures, not people."""
import unittest
from copy import deepcopy
from answer_policy import apply_policy,REFUSAL

def row(task='read_destination',state='match',fraction=1):
    inputs={'image':'fixture.png'}
    if task=='compare_destination':inputs['manifest_destination']='ОМСК'
    return {'id':'fixture_'+task,'instruction':'Какое направление напечатано на этикетке?',
      'inputs':inputs,'outputs':{'answer':'ОМСК','evidence_polygon':None},
      'meta':{'task':task,'image_id':'fixture','image_sha256':'abc','world_destination':'ОМСК',
       'state':state,'target_visibility_fraction':fraction,'target_polygon':[[1,1],[2,1],[2,2],[1,2]]}}
def review(status='readable',text='омск',digest='abc'):
    return {'image_id':'fixture','image_sha256':digest,'reviewer':'UNIT_TEST_FIXTURE_NOT_HUMAN',
      'reviewed_utc':'2026-11-11T00:00:00+00:00','legibility':status,'transcription':text}

class PolicyTests(unittest.TestCase):
    def test_unreviewed_visible_is_unknown_not_refusal(self):
        out=apply_policy(row());self.assertIsNone(out['outputs']['answer']);self.assertEqual(out['field_status']['legibility'],'unknown');self.assertFalse(out['field_status']['training_eligible'])
    def test_ocr_success_does_not_admit_answer(self):
        out=apply_policy(row(),ocr_observations=[{'text':'ОМСК','exact_match':True}]);self.assertIsNone(out['outputs']['answer'])
    def test_ocr_failure_does_not_create_unreadable(self):
        out=apply_policy(row(),ocr_observations=[{'text':'','error':True}]);self.assertEqual(out['field_status']['legibility'],'unknown');self.assertIsNone(out['outputs']['answer'])
    def test_proven_covered_read_refuses(self):
        out=apply_policy(row(state='covered',fraction=0),proof={'verified':True});self.assertEqual(out['outputs']['answer'],REFUSAL);self.assertIsNone(out['outputs']['evidence_polygon'])
    def test_proven_covered_compare_refuses_even_registry_equal(self):
        out=apply_policy(row('compare_destination','covered',0),proof={'verified':True});self.assertEqual(out['outputs']['answer'],REFUSAL)
    def test_unproven_cover_withheld(self):
        out=apply_policy(row(state='covered',fraction=0));self.assertIsNone(out['outputs']['answer']);self.assertFalse(out['field_status']['training_eligible'])
    def test_cover_visibility_contradiction_withheld(self):
        out=apply_policy(row(state='covered',fraction=1),proof={'verified':True});self.assertEqual(out['field_status']['answerability'],'annotation_conflict');self.assertIsNone(out['outputs']['answer'])
    def test_human_transcription_confirms_answer(self):
        out=apply_policy(row(),review=review());self.assertEqual(out['outputs']['answer'],'ОМСК');self.assertTrue(out['field_status']['training_eligible'])
    def test_compare_uses_visual_transcription(self):
        r=row('compare_destination');r['inputs']['manifest_destination']='ТОМСК';out=apply_policy(r,review=review());self.assertEqual(out['outputs']['answer'],'не совпадает')
    def test_human_unreadable_refuses(self):
        out=apply_policy(row(),review=review('unreadable',''));self.assertEqual(out['outputs']['answer'],REFUSAL)
    def test_human_inconclusive_remains_unknown(self):
        out=apply_policy(row(),review=review('unknown',''));self.assertIsNone(out['outputs']['answer']);self.assertFalse(out['field_status']['training_eligible'])
    def test_wrong_transcription_creates_conflict_not_latent_answer(self):
        out=apply_policy(row(),review=review(text='ТОМСК'));self.assertIsNone(out['outputs']['answer']);self.assertEqual(out['field_status']['answerability'],'annotation_conflict')
    def test_partial_can_be_human_readable(self):
        out=apply_policy(row(fraction=.8),review=review());self.assertEqual(out['outputs']['answer'],'ОМСК')
    def test_human_readable_on_proven_cover_is_conflict(self):
        out=apply_policy(row(state='covered',fraction=0),proof={'verified':True},review=review());self.assertIsNone(out['outputs']['answer']);self.assertEqual(out['field_status']['answerability'],'annotation_conflict')
    def test_wrong_image_review_rejected(self):
        with self.assertRaises(ValueError):apply_policy(row(),review=review(digest='other'))
    def test_extra_read_input_with_target_value_rejected(self):
        r=row();r['inputs']['manifest_destination']='ОМСК';out=apply_policy(r);self.assertEqual(out['field_status']['answerability'],'unsupported_scope');self.assertIsNone(out['outputs']['answer'])
    def test_read_question_leaks_answer_rejected(self):
        r=row();r['instruction']='Прочитай город ОМСК';out=apply_policy(r);self.assertEqual(out['field_status']['answerability'],'unsupported_scope')
    def test_source_row_unchanged(self):
        r=row();before=deepcopy(r);apply_policy(r,review=review());self.assertEqual(r,before)

if __name__=='__main__':unittest.main(verbosity=2)
