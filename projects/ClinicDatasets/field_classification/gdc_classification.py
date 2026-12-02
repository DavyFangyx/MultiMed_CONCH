# -*- coding: utf-8 -*-
"""GDC 门户临床词典 (gdc_clinical_dictionary.csv) 字段的四类信息学分类。

GDC[entity][field] = (cat, sub)

类别:
  D 疾病状态(含病人基本特征) — 基线时点的病人/疾病固有属性
  M 管理 — 记录过程的属性(何处/何时/如何记录)
  P 诊疗过程 — 由病情+医生决策共同决定的行为
  O 结局衍生 — 只有随访发生才能知道(基线不可知)
"""

GDC = {}
NOTES = {}

def _add(ent, cat, sub, *fields):
    d = GDC.setdefault(ent, {})
    for f in fields:
        d[f] = (cat, sub)

_SYS = ('batch_id', 'id', 'state', 'type', 'created_datetime', 'updated_datetime',
        'project_id', 'submitter_id', 'cases', 'diagnoses', 'follow_ups', 'slides')

_SYS_SUB = {
    'batch_id': '标识符', 'id': '标识符', 'type': '标识符',
    'project_id': '标识符', 'submitter_id': '标识符',
    'state': '系统元数据', 'created_datetime': '系统元数据', 'updated_datetime': '系统元数据',
    'cases': '关联链接', 'diagnoses': '关联链接', 'follow_ups': '关联链接', 'slides': '关联链接',
}

def _sys(*ents):
    for e in ents:
        for f in _SYS:
            if f in GDC.get(e, {}):
                continue
            GDC.setdefault(e, {})[f] = ('M', _SYS_SUB[f])

# ============ case ============
_add('case', 'M', '时间锚与流程', 'days_to_consent', 'index_date')
_add('case', 'O', '生存结局', 'consent_type')
_add('case', 'O', '随访状态', 'days_to_lost_to_followup', 'lost_to_followup')
_add('case', 'D', '组织病理', 'disease_type', 'primary_site')
_sys('case')

# ============ demographic ============
_add('demographic', 'D', '人口学',
     'age_at_index', 'days_to_birth', 'year_of_birth', 'year_of_birth_range',
     'country_of_birth', 'country_of_residence_at_enrollment', 'education_level',
     'marital_status', 'occupation_duration_years', 'population_group',
     'race', 'ethnicity', 'sex_at_birth')
_add('demographic', 'M', '时间锚与流程', 'age_is_obfuscated')
_add('demographic', 'O', '生存结局',
     'cause_of_death', 'cause_of_death_source', 'days_to_death', 'year_of_death', 'vital_status')
_sys('demographic')

# ============ diagnosis ============
_add('diagnosis', 'D', '人口学', 'age_at_diagnosis')
_add('diagnosis', 'D', '标志物与分子',
     'adrenal_hormone', 'ajcc_serum_tumor_markers',
     'double_expressor_lymphoma', 'double_hit_lymphoma',
     'medulloblastoma_molecular_classification', 'peritoneal_fluid_cytological_status')
_add('diagnosis', 'D', '分期分级',
     'ajcc_clinical_m', 'ajcc_clinical_n', 'ajcc_clinical_stage', 'ajcc_clinical_t',
     'ajcc_pathologic_m', 'ajcc_pathologic_n', 'ajcc_pathologic_stage', 'ajcc_pathologic_t',
     'ann_arbor_clinical_stage', 'ann_arbor_extranodal_involvement', 'ann_arbor_pathologic_stage',
     'calgb_risk_group', 'child_pugh_classification', 'clark_level',
     'cog_liver_stage', 'cog_neuroblastoma_risk_group',
     'eln_risk_classification', 'enneking_msts_grade', 'enneking_msts_metastasis',
     'enneking_msts_stage', 'enneking_msts_tumor_site',
     'ensat_clinical_m', 'ensat_pathologic_n', 'ensat_pathologic_stage', 'ensat_pathologic_t',
     'figo_stage', 'ishak_fibrosis_score', 'gleason_grade_group', 'gleason_grade_tertiary',
     'gleason_patterns_percent', 'gleason_score', 'primary_gleason_grade', 'secondary_gleason_grade',
     'igcccg_stage', 'inpc_grade', 'inrg_stage', 'international_prognostic_index',
     'irs_stage', 'iss_stage', 'masaoka_stage', 'mitosis_karyorrhexis_index',
     'tumor_grade', 'weiss_assessment_score',
     'who_cns_grade', 'who_nte_grade', 'uicc_clinical_m', 'uicc_clinical_n', 'uicc_clinical_stage',
     'uicc_clinical_t', 'uicc_pathologic_m', 'uicc_pathologic_n', 'uicc_pathologic_stage', 'uicc_pathologic_t')
_add('diagnosis', 'D', '体征与症状',
     'ann_arbor_b_symptoms', 'ann_arbor_b_symptoms_described', 'ann_arbor_b_symptoms_described_array',
     'first_symptom_longest_duration', 'first_symptom_prior_to_diagnosis')
_add('diagnosis', 'D', '组织病理',
     'burkitt_lymphoma_clinical_variant', 'classification_of_tumor', 'contiguous_organ_invaded',
     'esophageal_columnar_dysplasia_degree',
     'fab_morphology_code',
     'esophageal_columnar_metaplasia_present', 'gastric_esophageal_junction_involvement',
     'goblet_cells_columnar_mucosa_present', 'icd_10_code', 'inpc_histologic_group',
     'laterality', 'max_tumor_bulk_site',
     'melanoma_known_primary', 'metastasis_at_diagnosis', 'morphology',
     'ovarian_surface_involvement', 'primary_diagnosis',
     'satellite_nodule_present',
     'sites_of_involvement', 'sites_of_involvement_count', 'supratentorial_localization',
     'synchronous_malignancy', 'tissue_or_organ_of_origin', 'tumor_burden',
     'tumor_confined_to_organ_of_origin', 'tumor_depth', 'tumor_focality',
     'ulceration_indicator', 'weiss_assessment_findings', 'wilms_tumor_histologic_subtype')
_add('diagnosis', 'D', '病史与暴露', 'prior_malignancy')
_add('diagnosis', 'M', '时间锚与流程',
     'ajcc_staging_system_edition', 'figo_staging_edition_year', 'uicc_staging_system_edition',
     'days_to_diagnosis', 'diagnosis_is_primary_disease', 'tumor_grade_category', 'year_of_diagnosis')
_add('diagnosis', 'M', '标识符', 'tumor_of_origin')
_add('diagnosis', 'O', '随访状态',
     'days_to_last_follow_up', 'days_to_last_known_disease_status', 'last_known_disease_status')
_add('diagnosis', 'O', '复发与进展', 'days_to_recurrence', 'progression_or_recurrence')
_add('diagnosis', 'O', '治疗反应与治疗后状态',
     'best_overall_response', 'days_to_best_overall_response', 'residual_disease', 'tumor_regression_grade')
_add('diagnosis', 'P', '诊断方法与检查', 'cancer_detection_method', 'method_of_diagnosis')
_add('diagnosis', 'P', '治疗综合',
     'prior_treatment', 'cog_renal_stage', 'cog_rhabdomyosarcoma_risk_group',
     'inss_stage', 'irs_group', 'pediatric_kidney_staging')
_add('diagnosis', 'P', '手术与其他',
     'margin_distance', 'margins_involved_site', 'ovarian_specimen_status', 'site_of_resection_or_biopsy')
_sys('diagnosis')

# ============ exposure ============
_add('exposure', 'D', '人口学', 'occupation_type', 'occupation_duration_years')
_add('exposure', 'D', '病史与暴露',
     'age_at_last_exposure', 'age_at_onset',
     'alcohol_days_per_week', 'alcohol_drinks_per_day', 'alcohol_frequency',
     'alcohol_history', 'alcohol_intensity', 'alcohol_type',
     'asbestos_exposure_type', 'chemical_exposure_type', 'cigarettes_per_day',
     'environmental_tobacco_smoke_exposure', 'exposure_duration', 'exposure_duration_hrs_per_day',
     'exposure_duration_years', 'exposure_source', 'exposure_type', 'pack_years_smoked',
     'parent_with_radiation_exposure', 'secondhand_smoke_as_child', 'smoking_frequency',
     'time_between_waking_and_first_smoke', 'tobacco_smoking_onset_year', 'tobacco_smoking_quit_year',
     'tobacco_smoking_status', 'type_of_smoke_exposure', 'type_of_tobacco_used', 'use_per_day')
_sys('exposure')

# ============ family_history ============
_add('family_history', 'D', '病史与暴露',
     'relationship_age_at_diagnosis', 'relationship_primary_diagnosis', 'relationship_sex_at_birth',
     'relationship_type', 'relative_deceased', 'relative_smoker', 'relative_with_cancer_history',
     'relatives_with_cancer_history_count')
_sys('family_history')

# ============ follow_up ============
_add('follow_up', 'D', '组织病理',
     'barretts_esophagus_goblet_cells_present',
     'imaging_findings', 'imaging_result', 'imaging_suv', 'imaging_suv_max')
_add('follow_up', 'D', '病史与暴露', 'history_of_tumor', 'history_of_tumor_type')
_add('follow_up', 'D', '标志物与分子', 'peritoneal_washing_results')
_add('follow_up', 'O', '生存结局', 'ecog_performance_status', 'karnofsky_performance_status')
_add('follow_up', 'O', '随访状态', 'days_to_follow_up', 'year_of_follow_up', 'timepoint_category')
_add('follow_up', 'O', '复发与进展',
     'days_to_first_event', 'first_event', 'days_to_progression', 'days_to_progression_free',
     'days_to_recurrence', 'discontiguous_lesion_count', 'histologic_progression',
     'progression_or_recurrence', 'progression_or_recurrence_anatomic_site',
     'progression_or_recurrence_type',
     'evidence_of_progression_type', 'evidence_of_recurrence_type')
_add('follow_up', 'O', '治疗反应与治疗后状态',
     'adverse_event', 'adverse_event_grade', 'days_to_adverse_event', 'cause_of_response',
     'disease_response', 'treatment_emergent_adverse_event')
_add('follow_up', 'P', '诊断方法与检查',
     'days_to_imaging',
     'imaging_anatomic_site', 'imaging_type', 'scan_tracer_used',
     'recist_targeted_regions_number', 'recist_targeted_regions_sum')
_add('follow_up', 'P', '手术与其他', 'procedures_performed')
_add('follow_up', 'P', '药物', 'hormone_replacement_therapy_type')
_sys('follow_up')

# ============ molecular_test ============
_add('molecular_test', 'D', '标志物与分子',
     'aa_change', 'aneuploidy', 'chromosomal_translocation', 'clonality', 'copy_number',
     'loci_abnormal_count', 'mismatch_repair_mutation',
     'molecular_consequence', 'mutation_codon',
     'pathogenicity', 'ploidy', 'staining_intensity_value',
     'test_result', 'test_value', 'test_value_range',
     'variant_origin', 'variant_type', 'zygosity',
     'second_exon', 'transcript')
_add('molecular_test', 'D', '组织病理', 'mitotic_count')
_add('molecular_test', 'M', '时间锚与流程', 'staining_intensity_scale', 'test_units')
_add('molecular_test', 'M', '时间锚与流程',
     'blood_test_normal_range_lower', 'blood_test_normal_range_upper')
_add('molecular_test', 'O', '随访状态', 'timepoint_category')
_add('molecular_test', 'P', '诊断方法与检查',
     'antigen', 'biospecimen_type', 'biospecimen_volume', 'cell_count',
     'chromosome', 'chromosome_arm', 'cytoband', 'days_to_test',
     'exon', 'intron', 'gene_symbol', 'second_gene_symbol',
     'hpv_strain', 'laboratory_test', 'loci_count', 'locus',
     'molecular_analysis_method', 'specialized_molecular_test',
     'test_analyte_type',
     'histone_family', 'histone_variant',
     'mitotic_total_area')
_sys('molecular_test')

# ============ other_clinical_attribute ============
_add('other_clinical_attribute', 'D', '人口学', 'eye_color')
_add('other_clinical_attribute', 'D', '生理与生育',
     'bmi', 'body_surface_area', 'fertility_history', 'height', 'weight',
     'menopause_status', 'number_of_pregnancies', 'pregnancy_outcome', 'pregnant_at_diagnosis',
     'premature_at_birth', 'weeks_gestation_at_birth')
_add('other_clinical_attribute', 'D', '病史与暴露',
     'aids_risk_factors', 'cdc_hiv_risk_factors', 'comorbidities', 'risk_factors',
     'days_to_comorbidity', 'days_to_risk_factor', 'exercise_frequency_weekly',
     'pancreatitis_onset_year',
     'undescended_testis_history', 'undescended_testis_history_laterality')
_add('other_clinical_attribute', 'D', '体征与症状',
     'dlco_ref_predictive_percent', 'fev1_fvc_post_bronch_percent', 'fev1_fvc_pre_bronch_percent',
     'fev1_ref_post_bronch_percent', 'fev1_ref_pre_bronch_percent')
_add('other_clinical_attribute', 'D', '标志物与分子', 'cd4_count', 'nadir_cd4_count', 'hiv_viral_load')
_add('other_clinical_attribute', 'P', '手术与其他', 'hysterectomy_margins_involved')
_add('other_clinical_attribute', 'O', '随访状态', 'timepoint_category')
_add('other_clinical_attribute', 'O', '治疗反应与治疗后状态', 'hepatitis_sustained_virological_response')
_add('other_clinical_attribute', 'P', '诊断方法与检查',
     'comorbidity_method_of_diagnosis', 'risk_factor_method_of_diagnosis', 'viral_hepatitis_serology_tests')
_add('other_clinical_attribute', 'P', '药物',
     'haart_treatment_indicator',
     'hormonal_contraceptive_type', 'hormonal_contraceptive_use',
     'hormonal_replacement_therapy_status', 'hormone_replacement_therapy_type',
     'immunosuppressive_treatment_type', 'nononcologic_therapeutic_agents')
_add('other_clinical_attribute', 'P', '手术与其他',
     'hysterectomy_type',
     'undescended_testis_corrected', 'undescended_testis_corrected_age_range',
     'undescended_testis_corrected_laterality', 'undescended_testis_corrected_method')
_add('other_clinical_attribute', 'P', '治疗综合',
     'diabetes_treatment_type', 'oxygen_use_indicator', 'oxygen_use_type', 'reflux_treatment_type',
     'risk_factor_treatment', 'treatment_frequency', 'myasthenia_gravis_classification')
_sys('other_clinical_attribute')

# ============ pathology_detail ============
_add('pathology_detail', 'D', '组织病理',
     'anaplasia_present', 'anaplasia_present_type',
     'bone_marrow_malignant_cells', 'breslow_thickness', 'breslow_thickness_category',
     'columnar_mucosa_present',
     'dysplasia_degree', 'dysplasia_type', 'epithelioid_cell_percent_range',
     'extracapsular_extension', 'extracapsular_extension_present', 'extranodal_extension',
     'extraocular_nodule_size', 'extrascleral_extension_present', 'extrathyroid_extension',
     'greatest_tumor_dimension', 'gross_tumor_weight',
     'intratubular_germ_cell_neoplasia_present', 'largest_extrapelvic_peritoneal_focus',
     'lymph_node_involved_site', 'lymph_node_involvement',
     'lymph_nodes_positive',
     'lymphatic_invasion_present', 'metaplasia_present',
     'micrometastasis_present', 'morphologic_architectural_pattern',
     'necrosis_percent', 'necrosis_present', 'non_nodal_regional_disease', 'non_nodal_tumor_deposits',
     'number_proliferating_cells', 'percent_tumor_invasion', 'percent_tumor_nuclei',
     'perineural_invasion_present', 'peripancreatic_lymph_nodes_positive',
     'prcc_type', 'prostatic_chips_positive_count',
     'prostatic_involvement_percent', 'rhabdoid_percent', 'rhabdoid_present',
     'sarcomatoid_percent', 'sarcomatoid_present', 'spindle_cell_percent_range',
     'transglottic_extension', 'tumor_basal_diameter', 'tumor_burden',
     'tumor_depth_descriptor', 'tumor_depth_measurement',
     'tumor_infiltrating_lymphocytes', 'tumor_infiltrating_macrophages',
     'tumor_largest_dimension_diameter', 'tumor_length_measurement', 'tumor_level_prostate',
     'tumor_shape', 'tumor_thickness', 'tumor_width_measurement',
     'vascular_invasion_present', 'vascular_invasion_type', 'zone_of_origin_prostate')
_add('pathology_detail', 'M', '时间锚与流程', 'measurement_unit')
_add('pathology_detail', 'O', '随访状态', 'timepoint_category')
_add('pathology_detail', 'O', '复发与进展', 'histologic_progression_type')
_add('pathology_detail', 'O', '治疗反应与治疗后状态',
     'additional_pathology_findings', 'residual_tumor', 'residual_tumor_measurement')
_add('pathology_detail', 'P', '手术与其他',
     'lymph_node_dissection_method', 'lymph_node_dissection_site', 'margin_status',
     'lymph_nodes_removed', 'circumferential_resection_margin', 'prostatic_chips_total_count')
_add('pathology_detail', 'P', '诊断方法与检查',
     'consistent_pathology_review', 'days_to_pathology_detail',
     'lymph_nodes_tested', 'peripancreatic_lymph_nodes_tested', 'measurement_type')
_sys('pathology_detail')

# ============ treatment ============
_add('treatment', 'P', '手术与其他', 'margin_distance', 'margin_status', 'margins_involved_site')
_add('treatment', 'M', '时间锚与流程',
     'protocol_identifier', 'treatment_type', 'prescribed_dose_units', 'treatment_dose_units')
_add('treatment', 'O', '随访状态', 'timepoint_category')
_add('treatment', 'O', '复发与进展', 'initial_disease_status')
_add('treatment', 'O', '治疗反应与治疗后状态',
     'residual_disease', 'treatment_effect', 'treatment_effect_indicator',
     'treatment_outcome', 'treatment_outcome_duration', 'reason_treatment_ended')
_add('treatment', 'P', '药物',
     'chemo_concurrent_to_radiation', 'course_number', 'number_of_cycles',
     'drug_category', 'prescribed_dose',
     'regimen_or_line_of_therapy', 'route_of_administration', 'therapeutic_agents',
     'therapeutic_levels_achieved', 'therapeutic_target_level',
     'treatment_dose', 'treatment_dose_max',
     'treatment_duration', 'treatment_frequency')
_add('treatment', 'P', '放疗', 'number_of_fractions', 'radiosensitizing_agent')
_add('treatment', 'P', '手术与其他', 'embolic_agent')
_add('treatment', 'P', '治疗综合',
     'clinical_trial_indicator', 'days_to_treatment_end', 'days_to_treatment_start',
     'lesions_treated_number', 'pretreatment',
     'reason_treatment_not_given', 'treatment_anatomic_sites', 'treatment_intent_type',
     'treatment_or_therapy', 'treatment_type_administered')
_sys('treatment')

# ============ 判定备注 ============
NOTES = {
    ('case', 'index_date'): '日期混淆锚点 = 参照系 → M',
    ('case', 'consent_type'): '官方枚举含 Consent by Death, 可间接编码死亡结局 → O(按枚举含义判定, 与出现频率无关)',
    ('demographic', 'year_of_birth_range'): '出生年份区间的分类值(词典未声明由脱敏生成)',
    ('case', 'diagnoses'): '链接标识本身 = 结构管理信息 → M; 若为展开对象则按其承载信息归类(诊断对象 → D 类字段)',
    ('case', 'follow_ups'): '链接标识本身 → M; 展开对象承载混合类别信息, 按展开后各字段分别归类',
    ('case', 'cases'): '链接标识本身 → M; 展开对象按其承载信息归类',
    ('demographic', 'cases'): '链接标识本身 → M; 展开对象按其承载信息归类',
    ('case', 'primary_site'): 'WHO ICD-O 部位 = 疾病状态 → D(区别于 tissue_source_site 中心 → M)',
    ('case', 'disease_type'): 'WHO 疾病分类 = 疾病状态 → D',
    ('case', 'lost_to_followup'): '失访由随访产生 → O',
    ('demographic', 'days_to_birth'): '年龄编码 → D-人口学',
    ('demographic', 'year_of_death'): '死亡年份 → O',
    ('demographic', 'age_is_obfuscated'): '合规脱敏标志 = 记录流程 → M',
    ('diagnosis', 'year_of_diagnosis'): '诊断年份(用户示例) → M',
    ('diagnosis', 'days_to_diagnosis'): '主诊断日期 = 索引锚 → M',
    ('diagnosis', 'ajcc_staging_system_edition'): '分期系统版本 = 参照系 → M',
    ('diagnosis', 'tumor_grade_category'): '分级体系层数 = 参照系 → M',
    ('diagnosis', 'method_of_diagnosis'): '诊断方法(用户示例) → P',
    ('diagnosis', 'cancer_detection_method'): '发现途径 = 诊断行为 → P',
    ('diagnosis', 'prior_treatment'): '治疗史 = 医生决策产物 → P',
    ('diagnosis', 'cog_renal_stage'): 'COG 肾分期含切除完整性/术后残留/术中溢出等手术过程因素: 相同病情、不同手术可改变分期 → P(诊疗过程共同决定)',
    ('diagnosis', 'cog_rhabdomyosarcoma_risk_group'): '风险组结合分期+手术病理组+分子状态, 手术病理组受切除结果影响 → P(疾病与诊疗过程共同决定)',
    ('diagnosis', 'diagnosis_is_primary_disease'): '描述该诊断与研究主要关注疾病的关系 = 研究记录口径 → M(非"是否原发肿瘤")',
    ('diagnosis', 'fab_morphology_code'): 'FAB 形态学分型 = 形态学分类 → D-组织病理',
    ('diagnosis', 'inss_stage'): 'INSS 为术后分期, 切除程度直接参与分期判定 → P',
    ('diagnosis', 'irs_group'): 'IRS 分组按切除完整性/切缘/残留形成手术病理组 → P(同 cog_rhabdomyosarcoma_risk_group)',
    ('diagnosis', 'pediatric_kidney_staging'): 'COG/NWTS 分期枚举直接含"仅活检""切缘有肿瘤" → P',
    ('diagnosis', 'margin_distance'): '切缘距离取决于肿瘤范围与医生选择的切除边界 → P(非纯肿瘤属性)',
    ('diagnosis', 'margins_involved_site'): '受累切缘部位受切除范围影响 → P',
    ('diagnosis', 'ovarian_specimen_status'): '包膜完整/破裂/碎裂 = 标本物理状态, 含疾病因素亦受手术及标本处理影响 → P',
    ('diagnosis', 'site_of_resection_or_biopsy'): '描述实际选择的切除/活检部位 = 医生选择 → P(不等于疾病原发部位)',
    ('pathology_detail', 'margin_status'): '切缘状态 = 手术结果(切除边界决定) → P, 同 diagnosis.margin_distance 规则',
    ('treatment', 'margin_status'): '手术切缘 = 手术结果 → P(同 diagnosis 侧规则)',
    ('diagnosis', 'prior_malignancy'): '既往恶性肿瘤史 = 基线病史 → D',
    ('diagnosis', 'residual_disease'): '治疗后残余 → O(作输入会泄漏)',
    ('diagnosis', 'tumor_regression_grade'): '治疗后消退分级 → O',
    ('diagnosis', 'best_overall_response'): '治疗反应 → O',
    ('diagnosis', 'last_known_disease_status'): '末次已知疾病状态由随访产生 → O',
    ('diagnosis', 'metastasis_at_diagnosis'): '基线转移状态 → D(区别于复发转移 → O)',
    ('diagnosis', 'site_of_resection_or_biopsy'): '取材部位 = 疾病部位 → D',
    ('diagnosis', 'synchronous_malignancy'): '诊断时并存肿瘤 = 疾病状态 → D',
    ('diagnosis', 'icd_10_code'): '疾病状态编码 → D(非行政编码)',
    ('diagnosis', 'tumor_of_origin'): '指向主诊断节点的链接 → M',
    ('exposure', 'tobacco_smoking_onset_year'): '吸烟起始年份 = 病史内容 → D(区别于诊断年份 → M)',
    ('follow_up', 'imaging_findings'): '影像所见=疾病表现 → D; 所在实体(follow_up)不构成归 O 理由',
    ('follow_up', 'ecog_performance_status'): 'ECOG=5 明确编码死亡 → 整字段按结局排除优先 → O(量表取值含结局信息)',
    ('follow_up', 'karnofsky_performance_status'): 'Karnofsky=0 明确编码死亡 → O(同 ECOG)',
    ('follow_up', 'evidence_of_progression_type'): '特定结局的判定证据(类似死因来源) → O, 区别于一般诊断方法 → P',
    ('follow_up', 'timepoint_category'): '枚举含 First Complete Response/Progression/Recurrence 等直接结局信息 → O(排除优先)',
    ('follow_up', 'adverse_event'): '不良事件由治疗/随访产生 → O',
    ('follow_up', 'procedures_performed'): '随访期操作 = 诊疗行为 → P',
    ('follow_up', 'year_of_follow_up'): '随访年份由随访产生 → O',
    ('molecular_test', 'test_result'): '检测结果承载疾病状态信息 → D(检测行为本身 → P)',
    ('molecular_test', 'gene_symbol'): '检测对象 = 检查行为 → P',
    ('molecular_test', 'blood_test_normal_range_lower'): '检验参照范围 = 记录参照系 → M',
    ('molecular_test', 'biospecimen_type'): '检测样本类型 = 检查行为 → P',
    ('molecular_test', 'histone_family'): '与 gene_symbol 同角色 = 检测对象 → P(一致性修正)',
    ('molecular_test', 'mitotic_total_area'): '定义是计算核分裂指数时实际检查的总面积 = 测量范围 → P(非肿瘤面积)',
    ('molecular_test', 'second_exon'): '指变异涉及的第二个外显子 = 变异注释 → D(非检测项目)',
    ('molecular_test', 'staining_intensity_scale'): '三点/四点评分量表 = 结果解释参照体系 → M',
    ('molecular_test', 'test_units'): '单位描述数值表达方式, 结果由 test_value 承载 → M',
    ('molecular_test', 'transcript'): '特定遗传变异的转录本 = 变异注释 → D',
    ('other_clinical_attribute', 'viral_hepatitis_serology_tests'): '做了哪些检查(用户示例) → P',
    ('other_clinical_attribute', 'hepatitis_sustained_virological_response'): '治疗病毒学应答 → O',
    ('pathology_detail', 'consistent_pathology_review'): '两次专业病理判断是否一致 = 诊断复核与评价过程 → P(不因"质控"归纯 M)',
    ('pathology_detail', 'measurement_type'): '枚举为超声/病理/放射学 = 采用何种检查测量 → P',
    ('pathology_detail', 'lymph_node_dissection_method'): '清扫方式 = 手术行为 → P',
    ('pathology_detail', 'lymph_nodes_tested'): '病理检查范围 → P-诊断方法与检查(非肿瘤负荷)',
    ('pathology_detail', 'lymph_nodes_removed'): '活检/手术移除淋巴结的行为, 受清扫范围影响 → P; 词典不一致: description 写"移除数量"但类型为枚举 Yes/No, 不可当数值计数, 不可自行转换',
    ('pathology_detail', 'lymph_nodes_positive'): '实测阳性数受送检范围影响, 不等于全身真实阳性淋巴结总数(来源依赖, 后续分析需解释)',
    ('pathology_detail', 'days_to_pathology_detail'): '实际进行病理复核的时间 → P(区别于系统记录时间戳 → M)',
    ('pathology_detail', 'additional_pathology_findings'): '枚举混入 Platinum-resistant = 治疗反应/治疗后进展信息 → 整列按 O 排除优先',
    ('pathology_detail', 'prostatic_chips_total_count'): 'TURP 产生的组织条总数 = 手术/标本范围 → P(同淋巴结移除数规则)',
    ('pathology_detail', 'prostatic_chips_positive_count'): '标本中的疾病累及 → D; 受取材范围影响, 不能解释为整个前列腺的真实肿瘤负荷',
    ('pathology_detail', 'prostatic_involvement_percent'): '所检查标本中的疾病累及比例 → D; 同受取材范围影响',
    ('treatment', 'initial_disease_status'): '枚举含复发/进展/难治等状态, "某次治疗开始时"≠研究初诊基线 → 整列按 O 排除优先',
    ('treatment', 'reason_treatment_ended'): '枚举明确含 Death/Disease Progression/Adverse Event → O(排除优先)',
    ('treatment', 'treatment_outcome'): '治疗结局 → O',
    ('treatment', 'treatment_type'): '描述数据集中可用治疗记录的类别, 不能证明患者接受过该治疗 → M; 在线仓库定义与本地快照不同, 不得跨版本传播',
    ('treatment', 'treatment_or_therapy'): '是否接受指定类型的治疗 = 治疗行为 → P',
    ('treatment', 'treatment_type_administered'): '实际实施的治疗类型 = 治疗行为 → P',
    ('treatment', 'prescribed_dose_units'): '单位是数值表达的参照 → M(同 test_units 处理)',
    ('treatment', 'treatment_dose_units'): '单位是数值表达的参照 → M',
    ('other_clinical_attribute', 'hysterectomy_margins_involved'): '子宫切除标本切缘 = 手术结果 → P(切缘规则)',
    ('other_clinical_attribute', 'diabetes_treatment_type'): '枚举含 Diet 等非用药措施 → P-治疗综合(不限于药物)',
    ('other_clinical_attribute', 'treatment_frequency'): '接受 agent/regimen 的频率, 未严格限定药物 → P-治疗综合',
    ('other_clinical_attribute', 'myasthenia_gravis_classification'): 'MGFA Class V 直接以插管界定, 诊疗措施参与分级定义 → P(同手术分期规则)',
    ('other_clinical_attribute', 'dlco_ref_predictive_percent'): '病人测量值(以%预计值表达) → D; 区别于实验室参照范围(正常值上下限) → M',
    ('other_clinical_attribute', 'fev1_fvc_pre_bronch_percent'): '病人肺功能测量结果 → D(以%表达不是 M)',
    ('other_clinical_attribute', 'fev1_ref_pre_bronch_percent'): '病人肺功能测量结果 → D',
    ('other_clinical_attribute', 'fev1_fvc_post_bronch_percent'): '支气管舒张剂后测量, 检测条件保留',
    ('other_clinical_attribute', 'fev1_ref_post_bronch_percent'): '支气管舒张剂后测量, 检测条件保留',
    ('other_clinical_attribute', 'hepatitis_sustained_virological_response'): '明确描述肝炎治疗的持续病毒学应答 → O',
    ('other_clinical_attribute', 'nadir_cd4_count'): 'CD4 历史最低值 → D; 计算窗口未限定, 基线输入可用性需核对',
    ('treatment', 'treatment_effect'): '治疗病理效应(术后标本评估) → O',
    ('treatment', 'protocol_identifier'): '研究方案标识 = 参照系 → M',
}
