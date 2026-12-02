import subprocess, shlex, multiprocessing, collections, platform, pickle, inspect, functools
import os
import time
import subprocess
import shlex
import multiprocessing
import collections
import platform
import pickle
import inspect
import functools

import numpy as np
import pandas as pd

def _log_gpu_info(queue, queried_columns=None, ms_delay=50):
    if queried_columns == None:
        queried_columns = "timestamp,index,uuid,name,pci.bus_id,pstate,temperature.gpu,fan.speed,power.draw,power.limit,utilization.gpu,utilization.memory,memory.total,memory.used,memory.free,clocks.current.graphics,clocks.current.sm,clocks.current.memory,clocks.current.video,pcie.link.gen.current,pcie.link.width.current"
    cmd1 = f"nvidia-smi --query-gpu={queried_columns} --format=csv,noheader,nounits -lms {ms_delay}"
    proc = subprocess.Popen(shlex.split(cmd1), stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        queue.put(line)
def log_class(obj, logger, exclude=None):
    """
    Wraps all methods of the provided object's class (and its superclasses) to log their execution time and GPU usage using the provided DebuggingLogger.
    """
    if exclude is None:
        exclude = set()
    else:
        exclude = set(exclude)

    def _wrap_attribute(name, obj, logger, cls_name=None):
        if cls_name is None:
            cls_name = ""
        else:
            cls_name = cls_name + "."
        split_name = f"{cls_name}{name}"
        @functools.wraps(obj)
        def _wrapper(*args, **kwargs):
            logger.log_split()
            logger.start_split(split_name)
            output = obj(*args, **kwargs)
            logger.log_split()
            logger.end_split()
            return output
        return _wrapper

    previous_custom_class = None
    cls_name = None
    mro_classes = [c for c in type(obj).__mro__]
    mro_names = [c.__name__ for c in mro_classes]
    for cls_id in range(len(mro_classes)-1, -1, -1): # bottom-up MRO
        cls = mro_classes[cls_id]
        cls_name = '.'.join(mro_names[:cls_id+1])
        namespace = {}
        for attribute_name, attribute in cls.__dict__.items():
            if attribute_name in exclude:
                namespace[attribute_name] = attribute
                continue
            if attribute_name.startswith("__") and attribute_name.endswith("__"):
                namespace[attribute_name] = attribute
                continue

            if inspect.isfunction(attribute):
                namespace[attribute_name] = _wrap_attribute(name=attribute_name, obj=attribute, logger=logger, cls_name=cls_name)
            elif isinstance(attribute, classmethod):
                original_method = attribute.__func__
                wrapped_method = _wrap_attribute(name=attribute_name, obj=original_method, logger=logger, cls_name=cls_name)
                namespace[attribute_name] = classmethod(wrapped_method)
            elif isinstance(attribute, staticmethod):
                original_method = attribute.__func__
                wrapped_method = _wrap_attribute(name=attribute_name, obj=original_method, logger=logger, cls_name=cls_name)
                namespace[attribute_name] = staticmethod(wrapped_method)
            else:
                namespace[attribute_name] = attribute

        bases = (cls,) if previous_custom_class is None else (cls, previous_custom_class)
        previous_custom_class = type(cls.__name__, bases, namespace)

    LoggedClass = previous_custom_class
    obj.__class__ = LoggedClass
    return obj
class DebuggingLogger():
    def __init__(self, world_size=1, local_rank=0, global_rank=0, gpu_ms_delay=50, **kwargs):
        self.gpu_infos = {
            'world_size': int(world_size),
            'local_rank': int(local_rank),
            'global_rank': int(global_rank),
        }
        self.time_start = time.time()
        self.time_last_log = time.time()
        self.split_logs = dict()
        self.split_logs_aggregated = dict()
        self.save_path = kwargs.get('save_path', None)
        if self.save_path is not None:
            self.save_path = os.path.abspath(self.save_path)
            save_path_folder = os.path.dirname(self.save_path)
            if os.path.isdir(save_path_folder) is False:
                os.makedirs(save_path_folder, exist_ok=True)
        self.save_nvidia_df = kwargs.get('save_nvidia_df', False)
        self.nvidia_df = dict()
        self.current_split = []
        queue_gpu_logging = multiprocessing.Queue()
        gpu_queried_columns = "timestamp,index,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.used,memory.free"
        self.gpu_logging_process = {
            'queue': queue_gpu_logging,
            'process': multiprocessing.Process(target=_log_gpu_info, kwargs={'queue': queue_gpu_logging, 'queried_columns': gpu_queried_columns, 'ms_delay': gpu_ms_delay}),
            'columns': gpu_queried_columns,
            'ms_delay': gpu_ms_delay,
            'n_columns': len(gpu_queried_columns.split(',')),
            'values': {
                'n_values': 0,
                'removed_error_csv_format': 0,
                'removed_other_gpus': 0,
                'removed_wrong_values': 0,
                'wrong_values': dict(),
                'n_values_correct': 0,
            }
        }
        self.gpu_logging_process['process'].start()
        timeout_process_start = 30
        while self.gpu_logging_process['queue'].empty():
            time.sleep(gpu_ms_delay/1000)
            if time.time() - self.time_start > timeout_process_start:
                raise RuntimeError(f"[DebuggingLogger] Timeout ({timeout_process_start} sec) while waiting for the GPU logging process to start.")
        self.gpu_memory = pd.DataFrame(columns=['gpu_memory_percentage'], dtype='float64')
        cmd_columns = 'index,uuid,name,pci.bus_id,memory.total'
        cmd = f"nvidia-smi --query-gpu={cmd_columns} --format=csv,noheader,nounits"
        gpu_info_raw = [[v.strip() for v in l.split(',')] for l in subprocess.check_output(shlex.split(cmd), text=True).strip().split('\n')]
        df = pd.DataFrame(gpu_info_raw, columns=cmd_columns.split(','))
        df = df[df['index'].astype(int)==self.gpu_infos['local_rank']]
        assert len(df) == 1, f"[DebuggingLogger] Expected to find one GPU with local_rank={self.gpu_infos['local_rank']}, but found {len(df)} GPUs."
        self.gpu_infos.update({
            'gpu_index': int(df['index'].values[0]),
            'gpu_uuid': df['uuid'].values[0],
            'gpu_name': df['name'].values[0],
            'gpu_pci_bus_id': df['pci.bus_id'].values[0],
            'gpu_memory_total': float(df['memory.total'].values[0]),
        })
    def _aggregate_gpu_logs(self, discard_wrong=True, main_infos_reformat=True):
        gpu_logs = []
        while not self.gpu_logging_process['queue'].empty():
            line = self.gpu_logging_process['queue'].get()
            self.gpu_logging_process['values']['n_values'] += 1
            line = [l.strip() for l in line.strip().split(',')]
            if discard_wrong:
                if len(line) != self.gpu_logging_process['n_columns']:
                    self.gpu_logging_process['values']['removed_error_csv_format'] += 1
                    continue
            else:
                assert len(line) == self.gpu_logging_process['n_columns'], f"[DebuggingLogger] Expected {self.gpu_logging_process['n_columns']} columns but got {len(line)} columns for the gpu infos."
            gpu_logs.append(line)
        df = pd.DataFrame(gpu_logs, columns=self.gpu_logging_process['columns'].split(','))
        if self.save_nvidia_df:
            if 'df_original' not in self.nvidia_df.keys():
                self.nvidia_df['df_original'] = []
            self.nvidia_df['df_original'].append(df.copy())
        n_values_other_gpus = sum(df['index'].astype(int)!=self.gpu_infos['local_rank'])
        self.gpu_logging_process['values']['removed_other_gpus'] += n_values_other_gpus
        df = df[df['index'].astype(int)==self.gpu_infos['local_rank']]
        df.reset_index(drop=True, inplace=True)
        if main_infos_reformat:
            expected_format = {
                'memory.used': r'[0-9]+[.]?[0-9]*',
                'memory.free': r'[0-9]+[.]?[0-9]*',
                'utilization.gpu': r'[0-9]+[.]?[0-9]*',
                'utilization.memory': r'[0-9]+[.]?[0-9]*',
                'temperature.gpu': r'[0-9]+[.]?[0-9]*',
                'timestamp': r'[0-9]{4}/[0-9]{2}/[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}[.][0-9]{1,6}',
            }
            masks = dict()
            for df_key in list(expected_format.keys()):
                mask = df[df_key].str.match(expected_format[df_key]).astype(bool)
                masks[df_key] = mask
                wrong_values = collections.Counter(df[~mask][df_key].tolist())
                if df_key not in self.gpu_logging_process['values']['wrong_values'].keys():
                    self.gpu_logging_process['values']['wrong_values'][df_key] = dict()
                for wrong_value_name, wrong_value_count in wrong_values.items():
                    if wrong_value_name not in self.gpu_logging_process['values']['wrong_values'][df_key].keys():
                        self.gpu_logging_process['values']['wrong_values'][df_key][wrong_value_name] = 0
                    self.gpu_logging_process['values']['wrong_values'][df_key][wrong_value_name] += wrong_value_count
            mask = pd.Series([True] * len(df), index=df.index)
            for df_key in masks.keys():
                mask = mask & masks[df_key]
            n_values_wrong = sum(~mask)
            self.gpu_logging_process['values']['removed_wrong_values'] = n_values_wrong
            df = df[mask]
            self.gpu_logging_process['values']['n_values_correct'] += len(df)
            if len(df) == 0:
                return None
            df['memory.used'] = df['memory.used'].astype(float)
            df['memory.free'] = df['memory.free'].astype(float)
            df['_memory_total'] = df['memory.used'] + df['memory.free']
            df['_memory_percentage'] = 100 * df['memory.used'] / df['_memory_total']
            df['_gpu_util_percentage'] = df['utilization.gpu'].astype(float)
            df['_memory_util_percentage'] = df['utilization.memory'].astype(float)
            df['_timestamp'] = pd.to_datetime(df['timestamp'], format='%Y/%m/%d %H:%M:%S.%f')
            df['_temperature'] = df['temperature.gpu'].astype(float)
            results = {
                'average_memory_percentage': df['_memory_percentage'].mean(),
                'average_gpu_util_percentage': df['_gpu_util_percentage'].mean(),
                'average_memory_util_percentage': df['_memory_util_percentage'].mean(),
                'gpu_elapsed_time': (df['_timestamp'].max() - df['_timestamp'].min()).total_seconds() + self.gpu_logging_process['ms_delay'] / 1000.0,
                'average_temperature': df['_temperature'].mean(),
            }
            df['_timestamp_sec'] = df['timestamp'].str.split('.').str[0]
            df['_timestamp_sec'] = pd.to_datetime(df['_timestamp_sec'], format='%Y/%m/%d %H:%M:%S').astype(np.int64) / 10**9
            df['_timestamp_sec'] = df['_timestamp_sec'].astype(np.int64)
            df_gpu_memory = df.groupby('_timestamp_sec').tail(1)
            if len(df_gpu_memory) > 0:
                self.gpu_memory = pd.concat([self.gpu_memory, pd.DataFrame({'gpu_memory_percentage': df_gpu_memory['_memory_percentage'].values}, index=df_gpu_memory['_timestamp_sec'].values)], axis=0)
            if self.save_nvidia_df:
                if 'df_processed' not in self.nvidia_df.keys():
                    self.nvidia_df['df_processed'] = []
                self.nvidia_df['df_processed'].append(df.copy())
                if 'results' not in self.nvidia_df.keys():
                    self.nvidia_df['results'] = []
                self.nvidia_df['results'].append(results)
            return results
        else:
            return df
    def _process_split_name(self, name):
        if name is None:
            assert len(self.current_split) > 0, f"[DebuggingLogger._process_split_name] No current split to use as name."
            name = self.current_split[-1]
        else:
            name = str(name).lower().strip().replace(' ', '_')
        return name
    def start_split(self, name):
        assert isinstance(name, str), f"[DebuggingLogger.start_split] The split name must be a string."
        name = self._process_split_name(name)
        self.current_split.append(name)
    def end_split(self):
        self.current_split.pop()
    def log_split(self, name=None):
        name = self._process_split_name(name)
        gpu_infos = self._aggregate_gpu_logs(discard_wrong=True, main_infos_reformat=True)
        if gpu_infos is None:
            return None
        elapsed_time = time.time() - self.time_last_log
        self.time_last_log = time.time()
        if name not in self.split_logs_aggregated.keys():
            self.split_logs_aggregated[name] = {
                'total_time': 0.0,
                'total_gpu_time': 0.0,
                'average_memory_percentage': 0,
                'average_gpu_util_percentage': 0,
                'average_memory_util_percentage': 0,
                'average_temperature': 0,
                'n_logs': 0,
            }
        _percentage_new = elapsed_time / (self.split_logs_aggregated[name]['total_time'] + elapsed_time)
        _percentage_old = 1 - _percentage_new
        self.split_logs_aggregated[name] = {
            'total_time': self.split_logs_aggregated[name]['total_time'] + elapsed_time,
            'total_gpu_time': self.split_logs_aggregated[name]['total_gpu_time'] + gpu_infos['gpu_elapsed_time'],
            'average_memory_percentage': _percentage_old * self.split_logs_aggregated[name]['average_memory_percentage'] + _percentage_new * gpu_infos['average_memory_percentage'],
            'average_gpu_util_percentage': _percentage_old * self.split_logs_aggregated[name]['average_gpu_util_percentage'] + _percentage_new * gpu_infos['average_gpu_util_percentage'],
            'average_memory_util_percentage': _percentage_old * self.split_logs_aggregated[name]['average_memory_util_percentage'] + _percentage_new * gpu_infos['average_memory_util_percentage'],
            'average_temperature': _percentage_old * self.split_logs_aggregated[name]['average_temperature'] + _percentage_new * gpu_infos['average_temperature'],
            'n_logs': self.split_logs_aggregated[name]['n_logs'] + 1,
        }
    def print(self):
        message = f"[DEBUGLOG] GPU:{self.gpu_infos['global_rank'] + 1}/{self.gpu_infos['world_size']} (local_rank={self.gpu_infos['local_rank']} on {platform.node()})"
        message = message + f"\n\tGPU_NAME='{self.gpu_infos['gpu_name']}', GPU_MEMORY_TOTAL={self.gpu_infos['gpu_memory_total']:.0f} MiB, GPU_INDEX={self.gpu_infos['gpu_index']}, GPU_UUID={self.gpu_infos['gpu_uuid']}, GPU_PCI_BUS_ID={self.gpu_infos['gpu_pci_bus_id']}"
        total_time_splits = sum([v['total_time'] for v in self.split_logs_aggregated.values()])
        logged_time_percentage = total_time_splits / (time.time() - self.time_start) * 100
        message = message + f"\n\tLOGGED_TIME={total_time_splits:.2f} sec ({logged_time_percentage:.2f}%) over {len(self.split_logs_aggregated.keys())} different splits"
        message = message + f"\n\tnvidia-smi parsing: {self.gpu_logging_process['values']['n_values_correct']}/{self.gpu_logging_process['values']['n_values']} lines used -> csv_error={self.gpu_logging_process['values']['removed_error_csv_format']}, other_gpus={self.gpu_logging_process['values']['removed_other_gpus']}, wrong_values_error={self.gpu_logging_process['values']['removed_wrong_values']}"
        gpu_memory_percentages_n_values_printed = 11
        self.gpu_memory.sort_index(ascending=True, inplace=True)
        self.gpu_memory = self.gpu_memory.loc[~self.gpu_memory.index.duplicated(keep='last'), :]
        gpu_memory_percentages = self.gpu_memory['gpu_memory_percentage'].values
        if len(gpu_memory_percentages) == 0:
            message = message + "no nvidia-smi samples recorded"
            print(message)
            return
        gpu_memory_percentages_intervals = [i * (len(gpu_memory_percentages)-1)/(gpu_memory_percentages_n_values_printed-1) for i in range(gpu_memory_percentages_n_values_printed)]
        gpu_memory_percentages_time_interval = (time.time() - self.time_start) / (gpu_memory_percentages_n_values_printed - 1)
        message = message + f"\n\tGPU memory usage over time (every {gpu_memory_percentages_time_interval:.2f} sec): "
        gpu_memory_percentages_values_printed = []
        for x in gpu_memory_percentages_intervals:
            x0 = int(np.floor(x))
            x1 = int(np.ceil(x))
            if x0 == x1:
                gpu_memory_percentages_values_printed.append(gpu_memory_percentages[x0])
            else:
                v0 = gpu_memory_percentages[x0]
                v1 = gpu_memory_percentages[x1]
                v = v0 + (x - x0) * (v1 - v0) / (x1 - x0)
                gpu_memory_percentages_values_printed.append(v)
        gpu_memory_percentages_values_printed = [f"{v:.1f}%" for v in gpu_memory_percentages_values_printed]
        message = message + f"{', '.join(gpu_memory_percentages_values_printed)}"
        key_longest_len = max([len(key) for key in self.split_logs_aggregated.keys()])
        for key in self.split_logs_aggregated.keys():
            str_time_percentage = f"{self.split_logs_aggregated[key]['total_time'] / total_time_splits * 100:.2f}%".rjust(6, ' ')
            str_key = f"{key}:".ljust(key_longest_len + 1, ' ')
            str_gpu_util = f"{self.split_logs_aggregated[key]['average_gpu_util_percentage']:.1f}%,".ljust(7, ' ')
            str_gpu_mem_util = f"{self.split_logs_aggregated[key]['average_memory_util_percentage']:.1f}%,".ljust(7, ' ')
            str_gpu_mem = f"{self.split_logs_aggregated[key]['average_memory_percentage']:.1f}%,".ljust(7, ' ')
            str_gpu_temp = f"{self.split_logs_aggregated[key]['average_temperature']:.1f}°C".ljust(7, ' ')
            str_time = f"{self.split_logs_aggregated[key]['total_time']:.2f}"
            if self.split_logs_aggregated[key]['n_logs'] > 1:
                str_n_splits = f" | N_LOGS={self.split_logs_aggregated[key]['n_logs']}"
            else:
                str_n_splits = ""
            message = message + f"\n\t[{str_time_percentage}] {str_key} GPU_UTIL={str_gpu_util} GPU_MEM_UTIL={str_gpu_mem_util} GPU_MEM={str_gpu_mem} GPU_TEMP={str_gpu_temp} ({str_time} sec){str_n_splits}"
        print(message + '\n')
        return message
    def terminate(self):
        process = self.gpu_logging_process['process']
        queue = self.gpu_logging_process['queue']
        process.terminate()
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=2)
        process.close()
        # Do not wait at interpreter shutdown for a large nvidia-smi queue to
        # flush after its consumer has been terminated.
        queue.cancel_join_thread()
        queue.close()
        if self.save_path is not None:
            self.gpu_logging_process['queue'] = None
            self.gpu_logging_process['process'] = None
            with open(self.save_path, 'wb') as handle:
                pickle.dump(self, handle)
