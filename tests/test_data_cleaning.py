"""Behavioral checks with synthetic rows and independent source comparisons."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from src.data_cleaning import COLUMNS,audit,sha,write_csv
from src.eda import run

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/raw/london_merged.csv'
BASE=dict(timestamp='2015-01-04 00:00:00',cnt='0',t1='-2.0',t2='-4.0',hum='100',wind_speed='0',weather_code='1',is_holiday='0',is_weekend='1',season='3')
def read_rows(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

class AuditTests(unittest.TestCase):
    def fixture(self,rows):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        root=Path(t.name);path=root/'raw.csv';write_csv(path,COLUMNS,rows)
        return root,path
    def test_real_data_roundtrip_and_immutability(self):
        before=sha(SOURCE)
        with tempfile.TemporaryDirectory() as t:
            items,q,m,v=audit(SOURCE,t)
            self.assertEqual(sha(SOURCE),before)
            self.assertEqual(len(items),17414)
            self.assertEqual(len({x['dt'] for x in items}),17414)
            self.assertEqual(sum(i['partition']=='development' for i in items),10459)
            self.assertTrue(all(v.values()),v)
            with SOURCE.open(newline='') as f: raw=list(csv.DictReader(f))
            self.assertTrue(all(x['cnt']==float(raw[x['source_row_id']-2]['cnt']) for x in items))
            self.assertEqual(q['input_rows'],q['output_rows']+q['isolated_rows'])
            flags=read_rows(Path(t)/'results/eda/flagged_observations.csv')
            self.assertTrue(flags)
            self.assertTrue(all(x['partition']=='development' and x['status']=='retained_unverified' for x in flags))
    def test_parse_missing_invalid_duplicate_gap_and_dst_candidate(self):
        rows=[]
        def row(**kw):return {**BASE,**kw}
        rows += [row(timestamp='2015-03-29 00:00:00',cnt='9999'),row(timestamp='2015-03-29 00:00:00',cnt='9999'),row(timestamp='2015-03-29 00:00:00',cnt='5'),row(timestamp='2015-03-29 03:00:00',cnt=''),row(timestamp='bad',cnt='3'),row(timestamp='2015-03-29 04:00:00',cnt='-1',hum='101',wind_speed='-2',weather_code='99')]
        root,path=self.fixture(rows);items,q,m,v=audit(path,root)
        self.assertEqual(q['isolated_rows'],1);self.assertEqual(q['duplicate_rows'],3)
        self.assertEqual(q['naive_gap_events'],3)  # Two zero-interval duplicate transitions plus one gap.
        self.assertEqual(q['apparent_missing_hours'],2)
        self.assertEqual(items[0]['cnt'],9999);self.assertIsNone(next(x for x in items if x['timestamp']=='2015-03-29 03:00:00')['cnt'])
        self.assertEqual(items[0]['t1'],-2.0);self.assertIn('unknown',q['time_basis'])
        self.assertTrue(any(x['possibly_dst']=='possible' for x in read_rows(root/'results/eda/timestamp_gaps.csv')))
        self.assertEqual(len(read_rows(root/'results/eda/duplicate_records.csv')),3)
        self.assertIn('cnt:invalid_count',q['invalid_counts']);self.assertIn('hum:humidity_outside_percent_range',q['invalid_counts'])
        self.assertIn('wind_speed:negative_wind_speed',q['invalid_counts']);self.assertIn('weather_code:unknown_category',q['invalid_counts'])
        self.assertEqual(len(read_rows(root/'results/eda/isolated_rows.csv')),1)
    def test_nonfinite_and_empty_reports(self):
        root,path=self.fixture([{**BASE,'cnt':'10'}]);items,q,m,v=audit(path,root)
        for name in ('missingness','duplicate_records','flagged_observations','cleaning_log'):
            self.assertEqual(len(read_rows(root/f'results/eda/{name}.csv')),0)
        root,path=self.fixture([{**BASE,'t1':'inf','t2':'bogus'}]);items,q,m,v=audit(path,root)
        self.assertIsNone(items[0]['t1']);self.assertIsNone(items[0]['t2'])
        self.assertEqual(q['missing_cell_events'],2)
    def test_development_statistics_invariant_to_test_mutation(self):
        a=[{**BASE,'timestamp':'2015-01-04 00:00:00','cnt':'11'}, {**BASE,'timestamp':'2016-08-10 00:00:00','cnt':'7'}]
        b=[dict(x) for x in a];b[1]['cnt']='999999'
        ra,pa=self.fixture(a);rb,pb=self.fixture(b)
        ia,_,_,_=audit(pa,ra);ib,_,_,_=audit(pb,rb)
        da=[x['cnt'] for x in ia if x['partition']=='development']
        db=[x['cnt'] for x in ib if x['partition']=='development']
        self.assertEqual(da,db)
        self.assertEqual(json.loads((ra/'results/eda/diagnostic_rules.json').read_text()),json.loads((rb/'results/eda/diagnostic_rules.json').read_text()))
        self.assertNotEqual(ia[-1]['cnt'],ib[-1]['cnt'])
    def test_deterministic_products(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ia,qa,ma,va=audit(SOURCE,a);ib,qb,mb,vb=audit(SOURCE,b)
            sa=run(ia,a);sb=run(ib,b)
            self.assertEqual(qa,qb);self.assertEqual(sa,sb)
            self.assertEqual(sha(Path(a)/'data/processed/london_cleaned.csv'),sha(Path(b)/'data/processed/london_cleaned.csv'))
            self.assertEqual(sha(Path(a)/'results/eda/distribution_summary.csv'),sha(Path(b)/'results/eda/distribution_summary.csv'))

if __name__=='__main__':unittest.main()
