# 高校评估数据实体映射（学校 → 代码 → 上传域）

适用于 smart_data 与 smart_evaluation 两个库中「高校评估」类问题的实体解析。

## 学校代码与上传域（upload_domain）

- `smart_evaluation.manage_school` 用 `name` 存学校中文名，用整型的 `dept_code` 存学校主键。
- `smart_data.DATA_D68__*` / `DATA_D71__*` 等业务表的 `upload_domain` 是字符串型的学校上传域，取值与 `manage_school.dept_code` 相同。
- 二者换算：`CAST(manage_school.dept_code AS CHAR) = 业务表.upload_domain`；
  反向 `CAST(upload_domain AS SIGNED) = dept_code`。JOIN 或 WHERE 时注意整型与字符串的类型转换。
- `smart_data.XXSF_DIC` 是学校字典表，列 `XXDM`（5 位学校代码）、`XXDMFULL`（10 位全码，即 upload_domain）、`SF`（省份代码）。
  `XXDM` ↔ `XXDMFULL` 一一对应，`XXDMFULL` 即业务表的 `upload_domain`。
  例：`XXDM=10486 → XXDMFULL=4142010486`（武汉大学）；`XXDM=10487 → XXDMFULL=4142010487`（华中科技大学）。
- `smart_data.DATA_D68__XXGK` 是学校概况表，含 `XXMC`（学校名称/代码）、`XXDM`、`YWMC`、`upload_domain`，可按学校名或代码过滤，
  再取 `upload_domain` 关联同前缀 `DATA_D68__*` 表。

## 解析顺序（推荐）

1. 已知学校名：先查 `smart_evaluation.manage_school` 的 `name` → 得到 `dept_code`；
   或查 `smart_data.DATA_D68__XXGK` / `XXSF_DIC`。
2. 用 `dept_code` / `XXDMFULL` 作为 `upload_domain` 过滤 `DATA_D68__*` 或 `DATA_D71__*` 业务表。
3. 跨库关联直接使用目录中已确认的 cross-source link：
   `smart_evaluation.manage_school(dept_code) ↔ smart_data.DATA_D68__XXGK(upload_domain)`，
   通过 `cross_source_query` 组合两侧 SQL，不要逐库盲试 JOIN。

## 图书馆相关表

- `smart_data.DATA_D68__TSG` 与 `DATA_D71__TSG` 为高校图书馆情况表（同一结构，分属不同数据批次/年度）。
  关键列：`SL`（数量，个）、`YLSZWS`（阅览室座位数，个）、`TS`（图书，万册）、
  `SZZYL_DZTS`（电子图书，册）、`SZZYL_DZQK`（电子期刊，册）、`SZZYL_XWLW`（学位论文，册）、`SZZYL_YSP`（音视频，小时），
  以及 `upload_domain`、`update_at`、`upload_data_version`。
- 每所学校在 `DATA_D68__TSG` 中通常一行（`upload_domain` 唯一），查询时直接用 `upload_domain` 等值过滤。
