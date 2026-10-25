#!/usr/bin/env python3
# coding: utf-8

import datetime
import os
from rknn.api import RKNN
from sys import exit

def convert_model(onnx_model, target, output_dir, dataset, quantize, hybrid_quantize, quantize_analysis, output_names=None, trim_outputs=False):
    """转换模型的核心功能"""
    # 设置输出文件名
    base_name = os.path.splitext(os.path.basename(onnx_model))[0]
    rknn_model = os.path.join(output_dir, f"{base_name}_{target}.rknn")
    
    print(f"\n=== Converting model for {target} ===")
    
    rknn = RKNN(verbose=True)
    timedate_iso = datetime.datetime.now().isoformat()

    # pre-process config
    print('--> Config model')
    rknn.config(quantized_algorithm='kl_divergence',
                quantized_method='channel', 
                target_platform=target,
                optimization_level=3, 
                custom_string=f"converted by: qq: 232004040, email: 2302004040@qq.com at {timedate_iso}",
                model_pruning=True,
                std_values=[255.0, 255.0, 255.0])
    print('done')

    # Load ONNX model
    print('--> Loading model')
    effective_outputs = output_names if trim_outputs else None
    ret = rknn.load_onnx(model=onnx_model,
                         #inputs=['images'],
                         #input_size_list=[[1,3,640,640]],
                         outputs=effective_outputs)
    if ret != 0:
        print('Load model failed!')
        return ret
    print('done')

    if hybrid_quantize:
        if not output_names:
            print('Hybrid quantization requires detection head outputs. Provide --auto-heads or specify --model_type.')
            return -1
        subgraph_end = "output0"
        subgraphs = [
            [subgraph_start, subgraph_end] for subgraph_start in output_names
        ]
        print(f"--> Hybrid quantization step 1: {subgraphs}")   
        ret = rknn.hybrid_quantization_step1(dataset=dataset,
                                             custom_hybrid=subgraphs)
        
        if ret != 0:
            print('Hybrid quantization step 1 failed!')
            return ret
        print('done')
        rknn.release()
        rknn = RKNN(verbose=True)
        print(f"--> Hybrid quantization step 2: {subgraphs}")
        rknn.hybrid_quantization_step2(model_input=onnx_model.replace(".onnx", ".model"),
                                       data_input=onnx_model.replace(".onnx", ".data"),
                                       model_quantization_cfg=onnx_model.replace(".onnx", ".quantization.cfg"))
        print('done')

        if quantize_analysis:
            if dataset:
                dataset_dir = os.path.dirname(os.path.abspath(dataset))
                with open(dataset, 'r') as f:
                    relative_path = f.readline().strip()
                data_path = os.path.join(dataset_dir, relative_path)
            else:
                data_path = None
            print(f'--> Quantize analysis, dataset: {data_path}')
            rknn.accuracy_analysis(inputs=[data_path], target=target)
            print('done')
        print(f"--> Export RKNN model: {rknn_model}")
        rknn.export_rknn(rknn_model)
        print('done')
        return 0
        
        
    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=quantize, dataset=dataset, rknn_batch_size=None)
    if ret != 0:
        print('Build model failed!')
        return ret
    print('done')

    if quantize_analysis:
        if dataset:
            dataset_dir = os.path.dirname(os.path.abspath(dataset))
            with open(dataset, 'r') as f:
                relative_path = f.readline().strip()
            data_path = os.path.join(dataset_dir, relative_path)
        else:
            data_path = None
        print(f'--> Quantize analysis, dataset: {data_path}')
        rknn.accuracy_analysis(dataset=data_path, target=target)
        print('done')

    # Export
    print('--> Export RKNN model')
    ret = rknn.export_rknn(rknn_model)
    if ret != 0:
        print('Export RKNN model failed!')
        return ret
    print('done')
    
    return 0

def main():
    onnx_model = './yolov5-rk/best.onnx'
    output_dir = './yolov5-rk'
    dataset = './dataset.txt'
    quantize = True
    hybrid_quantize = False
    quantize_analysis = False
    head_outputs = ['/model.24/m.0/Conv_output_0', '/model.24/m.1/Conv_output_0', '/model.24/m.2/Conv_output_0']
    trim_outputs = True
    target = 'rk3568'

    os.makedirs(output_dir, exist_ok=True)
    print(f'\n=== Converting model for {target} ===')
    ret = convert_model(onnx_model, target, output_dir, dataset, quantize,
                        hybrid_quantize, quantize_analysis, head_outputs, trim_outputs)
    if ret != 0:
        exit(ret)

    print('\nConversion completed successfully.')

if __name__ == '__main__':
    main()
