import unittest
from measure_ocr import words

class TSVRegressionTests(unittest.TestCase):
    def test_headerless_word_not_lost(self):
        text='1\t1\t0\t0\t0\t0\t0\t0\t100\t50\t-1\t\n5\t1\t1\t1\t1\t1\t5\t6\t40\t12\t95\tПЕРМЬ\n'
        self.assertEqual([r['text'] for r in words(text)],['ПЕРМЬ'])
        self.assertEqual(words(text)[0]['left'],5)

    def test_optional_header_same_result(self):
        header='level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n'
        row='5\t1\t1\t1\t1\t1\t5\t6\t40\t12\t95\tПЕРМЬ\n'
        self.assertEqual(words(header+row),words(row))

    def test_unbalanced_quote_does_not_consume_next_row(self):
        text='5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t20\t"шум\n5\t1\t1\t1\t1\t2\t20\t0\t40\t10\t95\tПЕРМЬ\n'
        self.assertEqual([r['text'] for r in words(text)],['"шум','ПЕРМЬ'])

if __name__=='__main__':unittest.main()
