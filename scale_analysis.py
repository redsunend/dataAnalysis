import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class ScaleAnalyzer:
    def __init__(self, file_path):
        """初始化分析器并加载Excel文件"""
        self.file_path = file_path
        self.anxiety_df = None  # SAS焦虑自评量表数据
        self.depression_df = None  # SDS抑郁自评量表数据
        self.blood_test_df = None  # 化验单数据
        self.load_data()
        
    def load_data(self):
        """加载Excel文件中的各个sheet数据"""
        try:
            # 读取焦虑自评量表数据
            self.anxiety_df = pd.read_excel(self.file_path, sheet_name='焦虑自评')
            # 读取抑郁自评量表数据
            self.depression_df = pd.read_excel(self.file_path, sheet_name='抑郁自评')
            # 读取化验单数据
            self.blood_test_df = pd.read_excel(self.file_path, sheet_name='化验单总和')
            
            print(f"成功加载数据：")
            print(f"- 焦虑自评量表数据: {len(self.anxiety_df)} 条记录")
            print(f"- 抑郁自评量表数据: {len(self.depression_df)} 条记录")
            print(f"- 化验单数据: {len(self.blood_test_df)} 条记录")
            
        except Exception as e:
            print(f"加载数据时出错: {e}")
            
    def clean_data(self):
        """数据清洗"""
        print("\n=== 数据清洗 ===")
        
        # 处理焦虑自评量表数据
        if self.anxiety_df is not None:
            print("\n处理焦虑自评量表空值...")
            # 识别问卷题目列（从"1"到"20"）
            question_cols = [col for col in self.anxiety_df.columns if isinstance(col, str) and col.isdigit()]
            # 使用中位数填充问卷题目中的空值
            for col in question_cols:
                if col in self.anxiety_df.columns:
                    # 确保列是数值类型
                    try:
                        self.anxiety_df[col] = pd.to_numeric(self.anxiety_df[col], errors='coerce')
                        median_val = self.anxiety_df[col].median()
                        self.anxiety_df[col].fillna(median_val, inplace=True)
                    except:
                        pass
            
            # 显示处理后的信息
            print(f"焦虑自评量表 - 原始数据形状: {self.anxiety_df.shape}")
            print(f"焦虑自评量表 - 处理后缺失值数量: {self.anxiety_df.isnull().sum().sum()}")
        
        # 处理抑郁自评量表数据
        if self.depression_df is not None:
            print("\n处理抑郁自评量表空值...")
            # 识别问卷题目列（从"1"到"20"）
            question_cols = [col for col in self.depression_df.columns if isinstance(col, str) and col.isdigit()]
            # 使用中位数填充问卷题目中的空值
            for col in question_cols:
                if col in self.depression_df.columns:
                    # 确保列是数值类型
                    try:
                        self.depression_df[col] = pd.to_numeric(self.depression_df[col], errors='coerce')
                        median_val = self.depression_df[col].median()
                        self.depression_df[col].fillna(median_val, inplace=True)
                    except:
                        pass
            
            # 显示处理后的信息
            print(f"抑郁自评量表 - 原始数据形状: {self.depression_df.shape}")
            print(f"抑郁自评量表 - 处理后缺失值数量: {self.depression_df.isnull().sum().sum()}")
        
        # 处理化验单数据
        if self.blood_test_df is not None:
            print("\n处理化验单数据空值...")
            
            # 分类变量列表（填0）
            categorical_cols = ['心超', '感染', '糖尿病', '肝功能异常', '肾功能异常', '颈部超声', '高血压']
            # 连续变量列表（智能选择中位数或均值填充）
            continuous_cols = ['HDL', 'LDL', 'Lpa', 'TC', 'TG', '动脉硬化指数', '同型半胱氨酸']
            
            # 处理分类变量空值（填0）
            for col in categorical_cols:
                if col in self.blood_test_df.columns:
                    self.blood_test_df[col].fillna(0, inplace=True)
            
            # 处理连续变量空值（智能选择填充方式）
            for col in continuous_cols:
                if col in self.blood_test_df.columns:
                    try:
                        # 确保列是数值类型
                        self.blood_test_df[col] = pd.to_numeric(self.blood_test_df[col], errors='coerce')
                        
                        # 计算数据分布的偏度，决定使用均值还是中位数
                        if not self.blood_test_df[col].dropna().empty:
                            skewness = self.blood_test_df[col].skew()
                            
                            # 如果偏度绝对值小于0.5，数据近似正态分布，使用均值；否则使用中位数
                            if abs(skewness) < 0.5:
                                fill_value = self.blood_test_df[col].mean()
                                fill_method = "均值"
                            else:
                                fill_value = self.blood_test_df[col].median()
                                fill_method = "中位数"
                            
                            self.blood_test_df[col].fillna(fill_value, inplace=True)
                            print(f"  {col}: 使用{fill_method}({fill_value:.2f})填充空值")
                    except:
                        print(f"  {col}: 无法处理空值")
            
            # 显示处理后的信息
            print(f"化验单数据 - 原始数据形状: {self.blood_test_df.shape}")
            print(f"化验单数据 - 处理后缺失值数量: {self.blood_test_df.isnull().sum().sum()}")
    
    def analyze_basic_statistics(self):
        """基础统计分析"""
        print("\n=== 基础统计分析 ===")
        
        # 焦虑量表基本统计
        if self.anxiety_df is not None:
            print("\n焦虑自评量表(SAS)基本统计:")
            # 假设最后几列是总分和评估结果
            if len(self.anxiety_df.columns) >= 2:
                total_score_col = self.anxiety_df.columns[-2]  # 总分列
                result_col = self.anxiety_df.columns[-1]  # 评估结果列
                
                print(f"总分统计:")
                print(self.anxiety_df[total_score_col].describe())
                
                print(f"\n评估结果分布:")
                print(self.anxiety_df[result_col].value_counts())
        
        # 抑郁量表基本统计
        if self.depression_df is not None:
            print("\n抑郁自评量表(SDS)基本统计:")
            # 假设最后几列是总分和评估结果
            if len(self.depression_df.columns) >= 2:
                total_score_col = self.depression_df.columns[-2]  # 总分列
                result_col = self.depression_df.columns[-1]  # 评估结果列
                
                print(f"总分统计:")
                print(self.depression_df[total_score_col].describe())
                
                print(f"\n评估结果分布:")
                print(self.depression_df[result_col].value_counts())
    
    def analyze_demographic_relationship(self):
        """分析人口统计学变量(年龄、性别、工作)与量表得分的关系"""
        print("\n=== 人口统计学变量与量表得分关系分析 ===")
        
        # 分析焦虑量表
        if self.anxiety_df is not None:
            # 根据用户提供的列名信息设置
            anxiety_cols = {
                'gender': '性别',
                'age': '年龄',
                'job': '职业',
                'total_score': '总粗分',
                'standard_score': '标准总分',
                'category': '分类'
            }
            self._analyze_single_scale_demographics(self.anxiety_df, "SAS焦虑量表", anxiety_cols)
        
        # 分析抑郁量表
        if self.depression_df is not None:
            # 根据用户提供的列名信息设置
            depression_cols = {
                'gender': '性别',
                'age': '年龄',
                'job': '职业',
                'total_score': '总粗分',
                'standard_score': '标准总分',
                'category': '分类'
            }
            self._analyze_single_scale_demographics(self.depression_df, "SDS抑郁量表", depression_cols)
    
    def _analyze_single_scale_demographics(self, df, scale_name, col_mapping):
        """分析单个量表的人口统计学关系"""
        print(f"\n{scale_name}与人口统计学变量的关系:")
        
        # 提取列名
        gender_col = col_mapping.get('gender')
        age_col = col_mapping.get('age')
        job_col = col_mapping.get('job')
        total_score_col = col_mapping.get('total_score')
        standard_score_col = col_mapping.get('standard_score')
        
        # 检查必要的列是否存在
        missing_cols = []
        for col_name, col_value in col_mapping.items():
            if col_value not in df.columns:
                missing_cols.append(f"{col_name}: {col_value}")
        
        if missing_cols:
            print(f"警告：未找到以下列: {', '.join(missing_cols)}")
        
        # 性别与得分关系
        if gender_col in df.columns and total_score_col in df.columns:
            print(f"\n性别与{scale_name}总粗分的关系:")
            gender_score = df.groupby(gender_col)[total_score_col].mean()
            print(gender_score)
            
            # 可视化
            plt.figure(figsize=(8, 6))
            sns.barplot(x=gender_col, y=total_score_col, data=df)
            plt.title(f'{scale_name}总粗分的性别差异')
            plt.tight_layout()
            plt.savefig(f'results/{scale_name}_gender_comparison.png')
            print(f"性别对比图已保存为: results/{scale_name}_gender_comparison.png")
        
        # 年龄与得分关系
        if age_col in df.columns and total_score_col in df.columns:
            print(f"\n年龄与{scale_name}总粗分的关系:")
            # 计算相关系数
            try:
                # 确保年龄列是数值类型
                df[age_col] = pd.to_numeric(df[age_col], errors='coerce')
                
                # 去除NaN值
                valid_data = df[[age_col, total_score_col]].dropna()
                if len(valid_data) > 1:
                    correlation, p_value = stats.pearsonr(valid_data[age_col], valid_data[total_score_col])
                    print(f"皮尔逊相关系数: {correlation:.4f}, p值: {p_value:.4f}")
                    
                    # 可视化
                    plt.figure(figsize=(8, 6))
                    sns.scatterplot(x=age_col, y=total_score_col, data=valid_data)
                    sns.regplot(x=age_col, y=total_score_col, data=valid_data, scatter=False)
                    plt.title(f'{scale_name}总粗分与年龄的相关性')
                    plt.tight_layout()
                    plt.savefig(f'results/{scale_name}_age_correlation.png')
                    print(f"年龄相关性图已保存为: results/{scale_name}_age_correlation.png")
                else:
                    print("数据不足，无法计算相关性")
            except Exception as e:
                print(f"计算年龄相关性时出错: {e}")
        
        # 工作与得分关系
        if job_col in df.columns and total_score_col in df.columns:
            print(f"\n工作与{scale_name}总粗分的关系:")
            job_score = df.groupby(job_col)[total_score_col].mean().sort_values(ascending=False)
            print(job_score)
            
            # 可视化（如果工作类别不是太多）
            if len(job_score) <= 15:
                plt.figure(figsize=(10, 6))
                sns.barplot(x=job_score.values, y=job_score.index)
                plt.title(f'{scale_name}总粗分的作品差异')
                plt.tight_layout()
                plt.savefig(f'results/{scale_name}_job_comparison.png')
                print(f"工作对比图已保存为: results/{scale_name}_job_comparison.png")
            else:
                print("工作类别过多，不生成可视化图表")
    
    def analyze_blood_test_relationship(self):
        """分析化验单数据与量表得分的关系"""
        print("\n=== 化验单数据与量表得分关系分析 ===")
        
        # 确保所有数据都已加载
        if self.anxiety_df is None or self.depression_df is None or self.blood_test_df is None:
            print("警告：无法进行分析，因为某些数据未成功加载")
            return
        
        # 根据用户提供的列名信息
        anxiety_cols = {'name': '姓名', 'total_score': '总粗分'}
        depression_cols = {'name': '姓名', 'total_score': '总粗分'}
        
        # 检查必要的列是否存在
        missing_cols = []
        for col_name, col_value in anxiety_cols.items():
            if col_value not in self.anxiety_df.columns:
                missing_cols.append(f"焦虑量表中未找到: {col_value}")
        
        for col_name, col_value in depression_cols.items():
            if col_value not in self.depression_df.columns:
                missing_cols.append(f"抑郁量表中未找到: {col_value}")
        
        if missing_cols:
            print(f"警告: {', '.join(missing_cols)}")
        
        # 根据姓名合并数据
        try:
            # 合并焦虑量表和化验单数据
            merged_anxiety = pd.merge(
                self.anxiety_df, 
                self.blood_test_df, 
                on=anxiety_cols['name'], 
                how='inner'
            )
            
            # 合并抑郁量表和化验单数据
            merged_depression = pd.merge(
                self.depression_df, 
                self.blood_test_df, 
                on=depression_cols['name'], 
                how='inner'
            )
            
            # 获取化验单中的数值列（根据用户提供的列名）
            blood_test_numeric_cols = [
                'HDL', 'LDL', 'Lpa', 'TC', 'TG', '动脉硬化指数', '同型半胱氨酸'
            ]
            
            blood_test_categorical_cols = [
                '心超', '感染', '糖尿病', '肝功能异常', '肾功能异常', '颈部超声', '高血压'
            ]
            
            # 分析焦虑量表与化验单数值指标的相关性
            if anxiety_cols['total_score'] in merged_anxiety.columns:
                print("\n焦虑量表总粗分与化验数值指标的相关性:")
                for col in blood_test_numeric_cols:
                    if col in merged_anxiety.columns:
                        try:
                            # 确保列是数值类型
                            merged_anxiety[col] = pd.to_numeric(merged_anxiety[col], errors='coerce')
                            
                            # 去除NaN值
                            valid_data = merged_anxiety[[anxiety_cols['total_score'], col]].dropna()
                            if len(valid_data) > 1:
                                correlation, p_value = stats.pearsonr(
                                    valid_data[anxiety_cols['total_score']], 
                                    valid_data[col]
                                )
                                print(f"{col}: 相关系数={correlation:.4f}, p值={p_value:.4f}")
                                 
                                # 可视化相关性
                                plt.figure(figsize=(8, 6))
                                sns.scatterplot(x=col, y=anxiety_cols['total_score'], data=valid_data)
                                sns.regplot(x=col, y=anxiety_cols['total_score'], data=valid_data, scatter=False)
                                plt.title(f'焦虑量表总粗分与{col}的相关性')
                                plt.tight_layout()
                                plt.savefig(f'results/anxiety_{col}_correlation.png')
                        except Exception as e:
                            print(f"计算{col}与焦虑量表相关性时出错: {e}")
            
            # 分析抑郁量表与化验单数值指标的相关性
            if depression_cols['total_score'] in merged_depression.columns:
                print("\n抑郁量表总粗分与化验数值指标的相关性:")
                for col in blood_test_numeric_cols:
                    if col in merged_depression.columns:
                        try:
                            # 确保列是数值类型
                            merged_depression[col] = pd.to_numeric(merged_depression[col], errors='coerce')
                            
                            # 去除NaN值
                            valid_data = merged_depression[[depression_cols['total_score'], col]].dropna()
                            if len(valid_data) > 1:
                                correlation, p_value = stats.pearsonr(
                                    valid_data[depression_cols['total_score']], 
                                    valid_data[col]
                                )
                                print(f"{col}: 相关系数={correlation:.4f}, p值={p_value:.4f}")
                                 
                                # 可视化相关性
                                plt.figure(figsize=(8, 6))
                                sns.scatterplot(x=col, y=depression_cols['total_score'], data=valid_data)
                                sns.regplot(x=col, y=depression_cols['total_score'], data=valid_data, scatter=False)
                                plt.title(f'抑郁量表总粗分与{col}的相关性')
                                plt.tight_layout()
                                plt.savefig(f'results/depression_{col}_correlation.png')
                        except Exception as e:
                            print(f"计算{col}与抑郁量表相关性时出错: {e}")
            
            # 分析焦虑量表与化验分类指标的关系
            print("\n焦虑量表总粗分与化验分类指标的关系:")
            for col in blood_test_categorical_cols:
                if col in merged_anxiety.columns and anxiety_cols['total_score'] in merged_anxiety.columns:
                    try:
                        print(f"\n{col}:")
                        category_score = merged_anxiety.groupby(col)[anxiety_cols['total_score']].mean()
                        print(category_score)
                        
                        # 可视化
                        plt.figure(figsize=(8, 6))
                        sns.boxplot(x=col, y=anxiety_cols['total_score'], data=merged_anxiety)
                        plt.title(f'焦虑量表总粗分与{col}的关系')
                        plt.tight_layout()
                        plt.savefig(f'results/anxiety_{col}_comparison.png')
                    except Exception as e:
                        print(f"分析{col}与焦虑量表关系时出错: {e}")
            
            # 分析抑郁量表与化验分类指标的关系
            print("\n抑郁量表总粗分与化验分类指标的关系:")
            for col in blood_test_categorical_cols:
                if col in merged_depression.columns and depression_cols['total_score'] in merged_depression.columns:
                    try:
                        print(f"\n{col}:")
                        category_score = merged_depression.groupby(col)[depression_cols['total_score']].mean()
                        print(category_score)
                        
                        # 可视化
                        plt.figure(figsize=(8, 6))
                        sns.boxplot(x=col, y=depression_cols['total_score'], data=merged_depression)
                        plt.title(f'抑郁量表总粗分与{col}的关系')
                        plt.tight_layout()
                        plt.savefig(f'results/depression_{col}_comparison.png')
                    except Exception as e:
                        print(f"分析{col}与抑郁量表关系时出错: {e}")
            
            print("\n所有图表已保存到results目录中")
        
        except Exception as e:
            print(f"合并数据或分析时出错: {e}")
    
    def analyze_sleep_related_questions(self):
        """分析睡眠相关问题与睡眠质量的关系"""
        print("\n=== 睡眠相关问题分析 ===")
        
        # 分析焦虑量表中的睡眠相关问题
        if self.anxiety_df is not None:
            print("\n焦虑量表(SAS)中的睡眠相关问题:")
            self._extract_sleep_questions(self.anxiety_df, "SAS")
        
        # 分析抑郁量表中的睡眠相关问题
        if self.depression_df is not None:
            print("\n抑郁量表(SDS)中的睡眠相关问题:")
            self._extract_sleep_questions(self.depression_df, "SDS")
    
    def _extract_sleep_questions(self, df, scale_type):
        """从量表中提取睡眠相关问题"""
        # 查找包含睡眠相关关键词的列
        sleep_keywords = ['睡眠', '入睡', '失眠', '睡觉', '休息', '困倦']
        sleep_columns = []
        
        for col in df.columns:
            col_str = str(col)
            if any(keyword in col_str for keyword in sleep_keywords):
                sleep_columns.append(col)
        
        if sleep_columns:
            print(f"找到的睡眠相关问题列: {sleep_columns}")
            
            # 分析这些问题与总分的关系
            total_score_col = None
            for col in df.columns:
                if '总分' in str(col) or '得分' in str(col):
                    total_score_col = col
                    break
            
            if total_score_col is None and len(df.columns) >= 2:
                total_score_col = df.columns[-2]
            
            if total_score_col:
                print(f"\n睡眠相关问题与{total_score_col}的相关性:")
                
                # 计算每个睡眠问题与总分的相关性
                for sleep_col in sleep_columns:
                    try:
                        correlation, p_value = stats.pearsonr(df[sleep_col].dropna(), df[total_score_col].dropna())
                        print(f"{sleep_col}: 相关系数={correlation:.4f}, p值={p_value:.4f}")
                    except Exception as e:
                        print(f"计算{sleep_col}与总分相关性时出错: {e}")
        else:
            print("未找到明显的睡眠相关问题列")
    
    def generate_report(self):
        """生成完整分析报告"""
        print("\n=== 生成分析报告 ===")
        
        # 创建结果目录
        if not os.path.exists('results'):
            os.makedirs('results')
        
        # 执行所有分析
        self.clean_data()
        self.analyze_basic_statistics()
        self.analyze_demographic_relationship()
        self.analyze_blood_test_relationship()
        self.analyze_sleep_related_questions()
        
        print("\n分析完成！请查看输出结果和生成的图表。")

def main():
    """主函数"""
    file_path = r"c:\Users\RedSun\Documents\RedSun_Document\认知\scale_analysis\量表信息.xlsx"
    
    # 创建分析器实例
    analyzer = ScaleAnalyzer(file_path)
    
    # 生成分析报告
    analyzer.generate_report()

if __name__ == "__main__":
    main()