# -*- coding: utf-8 -*-
"""由 gdc_classification.py 生成 GDC 门户字段分类 CSV。

用法:
  python build_tables.py            # 生成全部 CSV
  python build_tables.py batch <start> <n>   # 打印一批供人工验收
"""
import csv, re, sys, json, importlib.util, os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

spec = importlib.util.spec_from_file_location('gdc_classification', f'{HERE}/gdc_classification.py')
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)

ENT_MAP = {'diagnoses': 'diagnosis', 'exposures': 'exposure', 'family_histories': 'family_history',
           'follow_ups': 'follow_up', 'demographic': 'demographic',
           'pathology_details': 'pathology_detail', 'molecular_tests': 'molecular_test',
           'other_clinical_attributes': 'other_clinical_attribute'}

def resolve_exp_path(p):
    parts = p.split('.')
    e = parts[0].rstrip(']').split('[')[0]
    e = ENT_MAP.get(e, e)
    for seg in parts[1:]:
        if seg.endswith('[]'):
            cand = seg.rstrip(']').split('[')[0]
            if cand in ENT_MAP:
                e = ENT_MAP[cand]
    f = parts[-1].rstrip(']').split('[')[0]
    return e, f

def load_gdc_dict():
    csv.field_size_limit(sys.maxsize)
    rows = list(csv.DictReader(open(f'{HERE}/../gdc_clinical/field_tables/gdc_clinical_dictionary.csv',
                                    encoding='utf-8-sig')))
    return {(r['entity'], r['field']): r for r in rows}

GDC_DICT = load_gdc_dict()

def load_exp_paths():
    files = [f'{HERE}/../../results/field_profile_lm0/field_lists/{c}/*.json'
             for c in ['TCGA-BLCA', 'TCGA-GBM', 'TCGA-HNSC', 'TCGA-KIRC', 'TCGA-LAML', 'TCGA_LIHC',
                       'TCGA-LUAD', 'TCGA-LUSC', 'TCGA-OV', 'TCGA-PAAD', 'TCGA-SKCM', 'TCGA-STAD']]
    import glob
    union = set()
    for pat in files:
        for f in glob.glob(pat):
            try:
                union |= set(json.load(open(f)).get('fields', []))
            except Exception:
                pass
    return sorted(union)

def build_gdc_rows():
    """严格以 gdc_clinical_dictionary.csv 的 542 行为锚(不含门户 JSON 结构链接)。"""
    dict_keys = sorted(GDC_DICT.keys())
    rows = []
    for ent, f in dict_keys:
        if f not in gc.GDC.get(ent, {}):
            raise SystemExit(f'词典行未分类: {ent}.{f}')
        cat, sub = gc.GDC[ent][f]
        r = GDC_DICT[(ent, f)]
        rows.append({
            'entity': ent, 'field': f, 'category': cat, 'subcategory': sub,
            'definition': r.get('description', ''),
            'note': gc.NOTES.get((ent, f), ''),
        })
    return rows

def build_exp_rows():
    paths = load_exp_paths()
    rows = []
    for p in paths:
        e, f = resolve_exp_path(p)
        cat, sub = gc.GDC.get(e, {}).get(f, ('?', '?'))
        r = GDC_DICT.get((e, f), {})
        rows.append({
            'path': p, 'entity': e, 'field': f, 'category': cat, 'subcategory': sub,
            'definition': r.get('description', ''), 'note': gc.NOTES.get((e, f), ''),
        })
    return rows

def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'batch':
        start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
        rows = build_gdc_rows()
        batch = rows[start:start + n]
        print(f"# GDC 批次 [{start + 1}-{start + len(batch)}] / 共 {len(rows)} 行\n")
        for i, r in enumerate(batch, start + 1):
            print(f"{i:4d}. [{r['entity']}] {r['field']}")
            print(f"     定义: {r['definition'][:200]}")
            print(f"     分类: {r['category']}-{r['subcategory']}"
                  + (f"  | 备注: {r['note']}" if r['note'] else ""))
        return
    os.makedirs(f'{HERE}/csv', exist_ok=True)
    for name, rows in [('gdc_portal_field_classification', build_gdc_rows()),
                       ('exp_field_set_classification', build_exp_rows())]:
        keys = list(rows[0].keys())
        with open(f'{HERE}/csv/{name}.csv', 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f'{name}.csv: {len(rows)} 行')

if __name__ == '__main__':
    main()
