#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""追溯 F2 继承的 F1 单倍型，与 R 的 F2RecodedByF1 对齐。"""

import numpy as np
import pandas as pd
import polars as pl
from pathlib import Path
from typing import Tuple, Optional, Dict
import logging
import argparse

from statstools.logging_utils import configure_logging

logger = logging.getLogger(__name__)


def clear_existing_parquet_files(output_dir: Path) -> int:
    """删除输出目录直属的旧Parquet文件，并返回删除数量"""
    existing_files = list(output_dir.glob('*.parquet'))
    for file_path in existing_files:
        file_path.unlink()
    return len(existing_files)


class HaplotypeTracer:
    """按 R 的分段和片段校正规则追溯 F2 继承的 F1 单倍型。"""

    def __init__(
        self,
        haps_file: str,
        sample_file: str,
        output_dir: str = "./output",
        min_fragment_len: int = 50,
        min_diff_snps: int = 10
    ):
        self.haps_file = Path(haps_file)
        self.sample_file = Path(sample_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.min_fragment_len = min_fragment_len
        self.min_diff_snps = min_diff_snps
        self.haplotype = None          # Polars DataFrame (.haps file)
        self.sample_info = None        # Polars DataFrame (.sample file)
        self.pedigree_map = None       # Polars DataFrame
        self.f2_ids = None

        # 映射表
        self.id2_to_row: Dict[str, int] = {}      # ID_2 → sample行索引
        self.id2_is_f0: Dict[str, bool] = {}      # ID_2 → 是否为F0个体
        self.id2_generation: Dict[str, str] = {}  # 世代标记

        # 统计信息
        self.stats = {
            'total_individuals': 0,
            'f0_count': 0,
            'f1_count': 0,
            'f2_count': 0,
            'other_count': 0,
            'snp_count': 0,
            'chromosome': None
        }

        logger.info(f"初始化追溯器: haps={haps_file}, sample={sample_file}")
        logger.info(f"参数: min_fragment_len={min_fragment_len}, min_diff_snps={min_diff_snps}")

    def load_sample(self) -> pl.DataFrame:
        """
        加载SHAPEIT2的.sample文件，并基于父母世代进行递进式世代判别
        """
        logger.info(f"加载sample文件: {self.sample_file}")

        df_pd = pd.read_csv(self.sample_file, sep=r'\s+', header=1, skiprows=0)
        df_pd = df_pd.fillna('')

        n_cols = df_pd.shape[1]

        if n_cols == 3:
            df_pd.columns = ['ID_1', 'ID_2', 'missing']
            df_pd['father'] = '0'
            df_pd['mother'] = '0'
            df_pd['sex'] = '0'
            df_pd['phenotype'] = '0'
        elif n_cols >= 7:
            df_pd.columns = ['ID_1', 'ID_2', 'missing', 'father', 'mother', 'sex', 'phenotype']
        else:
            col_names = ['ID_1', 'ID_2'] + [f'col_{i}' for i in range(2, n_cols)]
            df_pd.columns = col_names

        for col in df_pd.columns:
            df_pd[col] = df_pd[col].astype(str)

        df = pl.from_pandas(df_pd)
        self.sample_info = df

        # ===== 第一步：构建 ID_2 → 行索引 映射 =====
        self.id2_to_row = {}
        self.id2_is_f0 = {}
        self.id2_generation = {}

        for idx, row in enumerate(df.iter_rows(named=True)):
            id2 = str(row.get('ID_2', '')).strip()
            if id2 and id2 not in ['0', '0_0', '-9', 'NA', '']:
                self.id2_to_row[id2] = idx

        # ===== 第二步：识别 F0（ID_1 == "0_0"） =====
        f0_ids = set()
        for idx, row in enumerate(df.iter_rows(named=True)):
            id2 = str(row.get('ID_2', '')).strip()
            id1 = str(row.get('ID_1', '')).strip()
            if id2 and id2 not in ['0', '0_0', '-9', 'NA', '']:
                is_f0 = (id1 == "0_0")
                self.id2_is_f0[id2] = is_f0
                if is_f0:
                    f0_ids.add(id2)
                    self.id2_generation[id2] = 'F0'

        # ===== 第三步：识别 F1（父母均为 F0） =====
        f1_ids = set()
        for idx, row in enumerate(df.iter_rows(named=True)):
            id2 = str(row.get('ID_2', '')).strip()
            father = str(row.get('father', '0')).strip()
            mother = str(row.get('mother', '0')).strip()

            if not id2 or id2 in ['0', '0_0', '-9', 'NA', '']:
                continue
            if id2 in f0_ids:
                continue

            father_is_f0 = father in f0_ids
            mother_is_f0 = mother in f0_ids

            if father_is_f0 and mother_is_f0:
                f1_ids.add(id2)
                self.id2_generation[id2] = 'F1'

        # ===== 第四步：识别 F2（父母均为 F1） =====
        f2_ids = set()
        for idx, row in enumerate(df.iter_rows(named=True)):
            id2 = str(row.get('ID_2', '')).strip()
            father = str(row.get('father', '0')).strip()
            mother = str(row.get('mother', '0')).strip()

            if not id2 or id2 in ['0', '0_0', '-9', 'NA', '']:
                continue
            if id2 in f0_ids or id2 in f1_ids:
                continue

            father_is_f1 = father in f1_ids
            mother_is_f1 = mother in f1_ids

            if father_is_f1 and mother_is_f1:
                f2_ids.add(id2)
                self.id2_generation[id2] = 'F2'
            elif father in f2_ids or mother in f2_ids:
                self.id2_generation[id2] = 'F3+'
            else:
                self.id2_generation[id2] = 'Unknown'

        # ===== 第五步：统计信息 =====
        total_individuals = len(df)
        f0_count = len(f0_ids)
        f1_count = len(f1_ids)
        f2_count = len(f2_ids)
        other_count = total_individuals - f0_count - f1_count - f2_count

        invalid_count = sum(1 for row in df.iter_rows(named=True)
                            if str(row.get('ID_2', '')).strip() in ['0', '0_0', '-9', 'NA', ''])
        other_count -= invalid_count

        self.stats['total_individuals'] = total_individuals - invalid_count
        self.stats['f0_count'] = f0_count
        self.stats['f1_count'] = f1_count
        self.stats['f2_count'] = f2_count
        self.stats['other_count'] = other_count
        self.stats['f0_ids'] = f0_ids
        self.stats['f1_ids'] = f1_ids
        self.stats['f2_ids'] = f2_ids

        logger.info(f"加载完成: {df.height}个个体, ID_2映射: {len(self.id2_to_row)}个")
        logger.info(f"  世代统计: F0={f0_count}, F1={f1_count}, F2={f2_count}, 其他={other_count}")

        return df

    def load_haps(self, chrom: int) -> pl.DataFrame:
        """加载单条染色体的.haps文件"""
        haps_file = self.haps_file.parent / f"chr{chrom}.phased.duohmm.haps"
        if not haps_file.exists():
            haps_file = self.haps_file.parent / f"chr{chrom}.phased.duohmm.haps.gz"
            if not haps_file.exists():
                raise FileNotFoundError(f"找不到文件: chr{chrom}.phased.duohmm.haps")

        logger.info(f"加载haps文件: {haps_file}")

        df_pd = pd.read_csv(haps_file, sep=r'\s+', header=None)
        n_cols = df_pd.shape[1]

        col_names = ['chr', 'snp_id', 'pos', 'allele0', 'allele1'] + [f'col_{i}' for i in range(5, n_cols)]
        df_pd.columns = col_names[:n_cols]

        df = pl.from_pandas(df_pd)
        self.haplotype = df

        self.stats['snp_count'] = df.height
        self.stats['chromosome'] = chrom

        logger.info(f"加载完成: {df.height}个SNP, {df.width}列")
        return df

    def print_summary_statistics(self):
        """打印数据摘要统计信息"""
        logger.info("=" * 60)
        logger.info("数据摘要统计")
        logger.info("=" * 60)

        logger.info(f"  当前染色体: {self.stats.get('chromosome', 'N/A')}")
        logger.info(f"  SNP数量: {self.stats.get('snp_count', 0):,}")
        logger.info(f"  总个体数: {self.stats.get('total_individuals', 0):,}")

        f0_count = self.stats.get('f0_count', 0)
        f1_count = self.stats.get('f1_count', 0)
        f2_count = self.stats.get('f2_count', 0)
        other_count = self.stats.get('other_count', 0)

        logger.info(f"    世代分布:")
        logger.info(f"      F0: {f0_count}")
        logger.info(f"      F1: {f1_count}")
        logger.info(f"      F2: {f2_count}")
        logger.info(f"      其他: {other_count}")

        if f0_count > 0 and f1_count > 0 and f2_count > 0:
            logger.info(f"    ✅ F0 -> F1 -> F2 完整")
        else:
            logger.warning(f"    ⚠️ 世代链条不完整")

        if self.haplotype is not None:
            n_haps_cols = self.haplotype.width
            n_samples_in_haps = (n_haps_cols - 5) // 2
            logger.info(f"  .haps中个体数: {n_samples_in_haps:,}")

        if self.pedigree_map is not None:
            f2_traced = self.pedigree_map.height
            logger.info(f"  成功追溯的F2个体: {f2_traced:,}")
            f2_count = self.stats.get('f2_count', 0)
            if f2_count > 0:
                trace_rate = f2_traced / f2_count * 100
                logger.info(f"  追溯成功率: {trace_rate:.1f}%")

        logger.info("=" * 60)

    def get_haps_columns(self, row_idx: Optional[int]) -> Tuple[Optional[int], Optional[int]]:
        """获取.haps文件中某一行索引对应的两列编号（pat, mat）"""
        if row_idx is None:
            return None, None
        # .haps列结构: 0=chr,1=snp_id,2=pos,3=allele0,4=allele1, 然后每样本2列
        return (row_idx * 2) + 5, (row_idx * 2) + 6

    def build_pedigree_map(self) -> pl.DataFrame:
        """
        构建F2个体到其家族成员的列索引映射表
        与 R 脚本的 pedigree + pedigree_haps 逻辑一致
        """
        logger.info("构建家系列索引映射表...")

        f2_ids = self.stats.get('f2_ids', set())

        pedigree_records = []
        f2_traced_count = 0

        for idx, row in enumerate(self.sample_info.iter_rows(named=True)):
            f2_id = str(row.get('ID_2', '')).strip()

            # 只处理F2个体
            if f2_id not in f2_ids:
                continue

            father_id = str(row.get('father', '0')).strip()
            mother_id = str(row.get('mother', '0')).strip()

            # 查找F1父本和母本
            f1_father_row = self.id2_to_row.get(father_id)
            f1_mother_row = self.id2_to_row.get(mother_id)

            if f1_father_row is None or f1_mother_row is None:
                logger.debug(f"F2 {f2_id}: 父母 {father_id}/{mother_id} 未在ID_2映射中找到")
                continue

            # ---- 计算列索引 ----
            # .haps列结构：前5列为元数据，之后每样本2列（pat, mat）
            f2_pat, f2_mat = self.get_haps_columns(idx)
            f1_father_pat, f1_father_mat = self.get_haps_columns(f1_father_row)
            f1_mother_pat, f1_mother_mat = self.get_haps_columns(f1_mother_row)

            if None in [f2_pat, f2_mat, f1_father_pat, f1_father_mat,
                        f1_mother_pat, f1_mother_mat]:
                continue

            record = {
                'f2_id': f2_id,

                # F2 个体（.haps列索引）
                'f2_pat': f2_pat,
                'f2_mat': f2_mat,

                # F1 父本
                'f1_father_pat': f1_father_pat,
                'f1_father_mat': f1_father_mat,

                # F1 母本
                'f1_mother_pat': f1_mother_pat,
                'f1_mother_mat': f1_mother_mat,
            }
            pedigree_records.append(record)
            f2_traced_count += 1

        self.pedigree_map = pl.DataFrame(pedigree_records)
        self.f2_ids = self.pedigree_map['f2_id'].to_list() if pedigree_records else []

        logger.info(f"构建完成: 识别到 {f2_traced_count} 个F2个体")
        return self.pedigree_map

    def get_score(self, arr_m: np.ndarray, arr_n: np.ndarray) -> np.ndarray:
        """
        计算两个单倍型数组之间的差异（Hamming距离）
        对应R脚本的 GetScore 函数
        """
        return np.abs(arr_m - arr_n)

    def step_hap(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        z_arr: np.ndarray,
        val_y: int,
        val_z: int,
    ) -> np.ndarray:
        """从当前 SNP 起选择连续匹配更远的亲本单倍型。"""
        n_snps = len(x_arr)
        mismatches_y = np.append(np.flatnonzero(self.get_score(x_arr, y_arr) == 1), n_snps)
        mismatches_z = np.append(np.flatnonzero(self.get_score(x_arr, z_arr) == 1), n_snps)
        final_seq = np.zeros(n_snps, dtype=np.int64)
        last_parent = 0
        start = 0

        while start < n_snps:
            first_y = mismatches_y[np.searchsorted(mismatches_y, start)]
            first_z = mismatches_z[np.searchsorted(mismatches_z, start)]

            if first_y == n_snps and first_z == n_snps:
                final_seq[start:] = last_parent
                break
            if first_y == n_snps:
                final_seq[start:] = val_y
                break
            if first_z == n_snps:
                final_seq[start:] = val_z
                break

            if first_y == first_z:
                final_seq[start:first_y + 1] = last_parent or val_y
                start = first_y + 1
            elif first_z > first_y:
                final_seq[start:first_z] = val_z
                start = first_z
                last_parent = val_z
            else:
                final_seq[start:first_y] = val_y
                start = first_y
                last_parent = val_y

        return final_seq

    def correcting_haplotype(
        self,
        one_hap: np.ndarray,
        column_flag: int,
        ref_hap1: np.ndarray,
        ref_hap2: np.ndarray,
    ) -> np.ndarray:
        """按 R 的顺序处理稀有编码、短片段和低信息片段。"""
        hap = one_hap.copy()
        alleles = list(dict.fromkeys(one_hap))
        if len(alleles) < 2:
            if 0 < len(hap) <= 3:
                # R 将唯一且总计不超过 3 个位点的编码替换为 NA。
                return np.full(len(hap), None, dtype=object)
            return hap

        for allele, other in ((alleles[0], alleles[1]), (alleles[1], alleles[0])):
            same_allele = hap == allele
            if np.count_nonzero(same_allele) <= 3:
                hap[same_allele] = other
                return hap

        seen = set()
        while True:
            boundaries = np.r_[0, np.flatnonzero(hap[:-1] != hap[1:]) + 1, len(hap)]
            starts, ends = boundaries[:-1], boundaries[1:]
            short = ends - starts <= self.min_fragment_len
            if len(starts) == 1 or not np.any(short):
                break

            state = hap.tobytes()
            if state in seen:
                raise RuntimeError("R 校正的短片段循环重复了先前的来源编码")
            seen.add(state)
            for start, end in zip(starts[short], ends[short]):
                hap[start:end] = column_flag - hap[start:end]

        if len(starts) > 1:
            parent_diff = self.get_score(ref_hap1, ref_hap2)
            for start, end in zip(starts, ends):
                if parent_diff[start:end].sum() <= self.min_diff_snps:
                    hap[start:end] = column_flag - hap[start:end]

        return hap

    def trace_individual(self, pedigree_row: dict) -> Tuple[np.ndarray, np.ndarray]:
        """按 R 的八组全染色体评分选择父母方向，再追踪并校正。"""
        v3 = self.haplotype[:, pedigree_row['f2_pat']].to_numpy()
        v4 = self.haplotype[:, pedigree_row['f2_mat']].to_numpy()
        v5 = self.haplotype[:, pedigree_row['f1_father_pat']].to_numpy()
        v6 = self.haplotype[:, pedigree_row['f1_father_mat']].to_numpy()
        v11 = self.haplotype[:, pedigree_row['f1_mother_pat']].to_numpy()
        v12 = self.haplotype[:, pedigree_row['f1_mother_mat']].to_numpy()

        score = (
            self.get_score(v3, v5).sum() + self.get_score(v4, v11).sum(),
            self.get_score(v3, v5).sum() + self.get_score(v4, v12).sum(),
            self.get_score(v3, v6).sum() + self.get_score(v4, v11).sum(),
            self.get_score(v3, v6).sum() + self.get_score(v4, v12).sum(),
            self.get_score(v4, v5).sum() + self.get_score(v3, v11).sum(),
            self.get_score(v4, v5).sum() + self.get_score(v3, v12).sum(),
            self.get_score(v4, v6).sum() + self.get_score(v3, v11).sum(),
            self.get_score(v4, v6).sum() + self.get_score(v3, v12).sum(),
        )
        paternal, maternal = (v3, v4) if np.argmin(score) < 4 else (v4, v3)
        pat_hap = self.step_hap(paternal, v5, v6, 5, 6)
        mat_hap = self.step_hap(maternal, v11, v12, 11, 12)
        return (
            self.correcting_haplotype(pat_hap, 11, v5, v6),
            self.correcting_haplotype(mat_hap, 23, v11, v12),
        )

    def trace_chromosome(self, chrom: int):
        """
        对单条染色体执行完整追溯
        每个F2个体独立生成一个Parquet文件
        """
        logger.info(f"处理染色体 {chrom}...")

        try:
            self.load_haps(chrom)
            self.load_sample()
            self.build_pedigree_map()
            self.print_summary_statistics()
        except Exception as e:
            logger.error(f"加载染色体 {chrom} 数据失败: {e}")
            import traceback
            traceback.print_exc()
            return

        if self.pedigree_map is None or self.pedigree_map.height == 0:
            logger.error(f"染色体 {chrom}: 无有效的F2个体")
            return

        n_snps = self.haplotype.height
        n_individuals = self.pedigree_map.height

        chrom_output_dir = self.output_dir / f"chr{chrom}_individuals"
        chrom_output_dir.mkdir(parents=True, exist_ok=True)
        removed_count = clear_existing_parquet_files(chrom_output_dir)

        logger.info(f"开始追溯: 染色体 {chrom}, {n_snps}个SNP, {n_individuals}个F2个体")
        logger.info(f"  输出目录: {chrom_output_dir}")
        logger.info(f"  已清理旧Parquet文件: {removed_count}个")

        pos_array = self.haplotype['pos'].to_numpy().flatten()

        success_count = 0
        for idx, row in enumerate(self.pedigree_map.iter_rows(named=True)):
            f2_id = row['f2_id']

            if (idx + 1) % 50 == 0:
                logger.info(f"  处理进度: {idx+1}/{n_individuals} (成功: {success_count})")

            individual_file = chrom_output_dir / f"{f2_id}.parquet"

            try:
                pat_hap, mat_hap = self.trace_individual(row)
            except RuntimeError as error:
                raise RuntimeError(f"染色体 {chrom}，F2 个体 {f2_id}：{error}") from error

            current_df = pl.DataFrame(
                {
                    'F2_ID': f2_id,
                    'CHR': chrom,
                    'POS': pos_array,
                    'PAT_HAP': pat_hap.tolist(),
                    'MAT_HAP': mat_hap.tolist(),
                },
                schema_overrides={'PAT_HAP': pl.Int64, 'MAT_HAP': pl.Int64},
            )
            current_df.write_parquet(individual_file)
            success_count += 1

        logger.info(f"染色体 {chrom} 处理完成!")
        logger.info(f"  成功: {success_count} 个个体")


def main():
    parser = argparse.ArgumentParser(
        description='F2 到 F1 的逐 SNP 单倍型追溯（与 R 对齐）'
    )
    parser.add_argument('--haps', type=str, required=True,
                        help='SHAPEIT2输出的.haps文件路径')
    parser.add_argument('--sample', type=str, required=True,
                        help='SHAPEIT2输出的.sample文件路径')
    parser.add_argument('--output', type=str, default='./output',
                        help='输出目录（默认: ./output）')
    parser.add_argument('--chrom', type=int, required=True,
                        help='要处理的染色体编号')
    parser.add_argument('--min-frag-len', type=int, default=50,
                        help='短片段翻转的 SNP 数上限，包含两端（默认: 50）')
    parser.add_argument('--min-diff-snps', type=int, default=10,
                        help='低信息片段翻转的差异 SNP 数上限（默认: 10）')

    args = parser.parse_args()

    configure_logging(
        Path(args.output),
        "f2trace_haplotype",
        f"chr{args.chrom}",
    )

    tracer = HaplotypeTracer(
        args.haps,
        args.sample,
        args.output,
        args.min_frag_len,
        args.min_diff_snps
    )

    tracer.trace_chromosome(args.chrom)

    logger.info(f"染色体 {args.chrom} 处理完成！")


if __name__ == "__main__":
    main()
