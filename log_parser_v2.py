"""Utility to check log-output.

This module analyses the experiment logs and returns summary statistics.

Usage example:
    python log_parser_v2.py "directory_with_logs"

All logs are expected to be in "directory_with_logs". To customise log processing, filter.properties can be placed into the dir.
Example of the file:

.*4681118.*.out=(lookahead|leap|sgd)
.*4674170.*.out=(netline|dz)

In the example, cs-dq aka netline and so-dz aka dz are parsed from files .*4674170.*.out, and lookahead, leap and sgd are
parsed from .*4681118.*.out
"""

from contextlib import suppress
import re
import sys
import numpy as np
from pathlib import Path

def merge_results(dict_aggr, key, value):
    ary = dict_aggr.get(key, np.array([]))
    ary = np.append(ary, value)
    dict_aggr[key] = ary

def merge_dicts(dict_aggr, dict_src):
    for key, value in dict_src.items():
        merge_results(dict_aggr, key, value)


class FileStat:
    PATTERN_HEADER = r".* manual_seed=([\d.]+) started .*"
    PATTERN_LINE = r"experiment ([\w-]+) .*? time .*?([\d.]+) .*? test_error : .*?([\d.]+) %"

    def __init__(self, file_name, exp_filter = ".*"):
        self.file_name = file_name
        self.exp_filter = exp_filter
        self.test_error_dict = {}
        self.train_time_dict = {}
        self.manual_seed = -1

    def process_line(self, line):
        match_hdr = re.search(self.PATTERN_HEADER, line)
        if match_hdr:
            manual_seed = match_hdr.groups()
            self.manual_seed = int(manual_seed[0])
        else:
            match_line = re.search(self.PATTERN_LINE, line)
            if match_line:
                exp_name, train_time, test_error = match_line.groups()
                if re.search(self.exp_filter, exp_name):
                    merge_results(self.test_error_dict, exp_name, float(test_error))
                    merge_results(self.train_time_dict, exp_name, float(train_time))

    def top_acc(self):
        aggr = {}
        for key, value in self.test_error_dict.items():
            aggr[key] = 100.0 - float(value.min())
        return aggr


class LogParser:

    def load_params(filepath: str) -> dict:
        params = {}
        with suppress(FileNotFoundError):
            with open(filepath, "r", encoding="utf-8") as file:
                for line in file:
                    # Remove inline comments and surrounding whitespace
                    line = line.split("#", 1)[0].strip()
                    if not line or "=" not in line:
                        continue

                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip()
                    params[key] = val

        return params

    def __init__(self, directory, config_name = "filter.properties"):
        self.directory = directory
        self.params = LogParser.load_params(directory + "/" + config_name)
        self.file_stat_dict = {}

    def filter_filename(self, file_name):
        if (len(self.params) == 0):
            return ".*"
        else:
            for filemask, exp_filter in self.params.items():
                if re.search(filemask, file_name):
                    return exp_filter
            return ""

    def parse_logs(self):
        dir_path = Path(self.directory)

        out_files = list(dir_path.glob("*.out"))
        for out_file in out_files:
            exp_filter = self.filter_filename(out_file.name)
            if (exp_filter != ""):
                fileStat = FileStat(out_file.name, exp_filter)
                with open(out_file, "r", encoding="utf-8") as file:
                    for line in file:
                        clean_line = line.rstrip("\n")
                        fileStat.process_line(clean_line)
                ary = self.file_stat_dict.get(fileStat.manual_seed, np.array([]))
                ary = np.append(ary, fileStat)
                self.file_stat_dict[fileStat.manual_seed] = ary

    def top_acc_per_seed(self):
        tmp_stats = {}
        for sed, fileStats in self.file_stat_dict.items():
            for fileStat in fileStats:
                dct = tmp_stats.get(sed, {})
                merge_dicts(dct, fileStat.top_acc()) 
                tmp_stats[sed] = dct
        res_stats = {}
        for sed, dct in tmp_stats.items():
            res_dct = {}
            for exp, lst in dct.items():
                res_dct[exp] = lst.mean()
            res_stats[sed] = res_dct
        return res_stats

    def report(self):
        acc_per_exp = {}
        acc_per_seed = self.top_acc_per_seed()
        for sed, dct in acc_per_seed.items():
            valueStr = ""
            for exp, acc in dct.items():
                ary = acc_per_exp.get(exp, np.array([]))
                ary = np.append(ary, acc)
                acc_per_exp[exp] = ary
                dta = f"{exp}: {acc:.3f}"
                valueStr = dta if valueStr == "" else valueStr + ", " + dta
            print(f"Seed: {sed}, {valueStr}")

        valueStr = "; ".join([f"{key}: mean={list.mean():.3f}, std={np.std(list):.3f}" for key, list in acc_per_exp.items()])
        print(f"Summary\n{valueStr}")

    def compare_two(self, one, two):
        acc_per_seed = self.top_acc_per_seed()
        hit_one, hit_two = 0, 0
        for _, dct in acc_per_seed.items():
            acc_one, acc_two = .0, .0
            for exp, acc in dct.items():
                if exp == one:
                    acc_one = acc
                elif exp == two:
                    acc_two = acc
            if acc_one > acc_two:
                hit_one += 1
            elif acc_one < acc_two:
                hit_two += 1
        print(f"Comparison {one} vs {two}: {hit_one}/{hit_two}")


args = sys.argv
if len(args) >= 2:
    dir_str = args[1]
else:
    dir_str = './'

parser = LogParser(dir_str)
parser.parse_logs()
parser.report()
parser.compare_two("netline", "lookahead")
parser.compare_two("netline", "dz")
