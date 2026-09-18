# -*- coding: utf-8 -*-
"""判断某年是否为闰年。

闰年规则：
1. 能被 400 整除的年份是闰年；
2. 能被 4 整除但不能被 100 整除的年份是闰年；
3. 其余年份为平年。
"""


def is_leap(year):
    """判断某一年是否为闰年。

    参数:
        year: 整数，表示要判断的年份。

    返回:
        True  表示该年是闰年；
        False 表示该年是平年。
    """
    # 能被 400 整除，一定是闰年（例如 2000 年）
    if year % 400 == 0:
        return True
    # 能被 100 整除但不能被 400 整除，是平年（例如 1900 年）
    if year % 100 == 0:
        return False
    # 能被 4 整除的年份是闰年（例如 2024 年）
    if year % 4 == 0:
        return True
    # 其余年份为平年（例如 2023 年）
    return False


def main():
    """从输入读取年份，并输出是否为闰年的判断结果。"""
    # 获取用户输入的年份，并转换为整数
    year = int(input("请输入一个年份："))

    # 调用 is_leap 函数进行判断
    if is_leap(year):
        print(f"{year} 年是闰年。")
    else:
        print(f"{year} 年是平年。")


if __name__ == "__main__":
    main()
