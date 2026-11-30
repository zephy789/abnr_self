import onnx
import numpy as np

def replace_init(model, replace_dict):
    for init in model.graph.initializer:
        name = init.name
        if name in replace_dict:
            value = replace_dict[name]
            init.CopyFrom(onnx.numpy_helper.from_array(value, name=name))
    return model

def replace_zp_and_scale_first(quant_model, float_bias_info):
    replace_dict = {}
    for init in quant_model.graph.initializer:
        if 'scale' in init.name:
            name = init.name
            if 'output' in name or 'onnx' in name or '67' in name:
                _, scale, _, _ = info_match(key_1d0, "key_1d0", name, float_bias_info)
                if scale is None:
                    _, scale, _, _ = info_match(key_0d25, "key_0d25", name, float_bias_info)
                    if scale is None:
                        _, scale, _, _ = info_match(key_constant, "key_constant", name, float_bias_info)
                        if scale is None:
                            print('others ',name)
                replace_dict[name] = np.array(scale, dtype=np.float32)
                zp_name = name.replace('scale', 'zero_point')
                if zp_name == "_outc_conv_Conv_output_0_zero_point" or zp_name == "_Constant_output_0_zero_point":
                    replace_dict[zp_name] = np.array(0, dtype=np.int16)
                else:
                    replace_dict[zp_name] = np.array(-32768, dtype=np.int16)
            else:
                print('others ',name)

    quant_model = replace_init(quant_model, replace_dict)
    return quant_model

def check_weight_and_replace_bias_second(quant_model, float_bias_info):
    replace_dict = {}
    for init in quant_model.graph.initializer:
        if 'scale' in init.name:
            name = init.name
            if 'output' in name:
                key, scale, float_bias_name, float_weight_name = info_match(key_1d0, "key_1d0", name, float_bias_info)
                if scale is None:
                    key, scale, float_bias_name, float_weight_name = info_match(key_0d25, "key_0d25", name, float_bias_info)
                    if scale is None:
                        key, scale, float_bias_name, float_weight_name = info_match(key_0d25, "key_constant", name, float_bias_info)
                        if scale is None:
                            print('others ',name)
                if float_bias_name is not None:
                    print(float_bias_name)
                    quant_weight_dict = find_quant_init_info(quant_model, key)
                    float_weight = float_weight_info[float_weight_name]
                    # compare quant / float weight 
                    quant_bias_dict = find_quant_init_info(quant_model, key, atype='bias')
                    input_scale_info = find_node_input(quant_model, list(quant_weight_dict.keys())[0], list(quant_bias_dict.keys())[0])
                    input_scale = list(input_scale_info.values())[0]
                    weight_scale = list(quant_weight_dict.values())[1]
                    replace_dict[list(quant_bias_dict.keys())[1]] = np.array(input_scale * weight_scale, dtype=np.float32)

    quant_model = replace_init(quant_model, replace_dict)
    return quant_model

def find_node_input(quant_model, weight_name, bias_name):
    weight_name = weight_name + '_dequantized'# .replace('quantized', 'dequantized')
    bias_name = bias_name + '_dequantized'# .replace('quantized', 'dequantized')
    for node in quant_model.graph.node:
        if weight_name in node.input and bias_name in node.input:
            input_name = node.input[0]
            for node in quant_model.graph.node:
                if input_name in node.output:
                    input_scale_name = node.input[1]
                    for init in quant_model.graph.initializer:
                        if init.name == input_scale_name:
                            return {input_scale_name: onnx.numpy_helper.to_array(init)}

def find_float_weight(model):
    float_weight_info = {}
    float_bias_info = {}
    for node in model.graph.node:
        if node.op_type == 'Conv' or node.op_type == 'Gemm':
            print(node.name, node.input)
            float_bias_info[node.input[2]] = (node.input[0], node.input[1])
            for init in model.graph.initializer:
                if init.name == node.input[1]:
                    float_weight_info[init.name] = onnx.numpy_helper.to_array(init)
    return float_weight_info, float_bias_info
                   

def info_match(key_words, method, name, float_bias_info):
    for key in key_words:
        if key in name:
            if method == "key_1d0":
                scale = (1 - 0) / 65535
            elif method == "key_0d25":
                scale = (0.25 - 0) / 65535
            elif method == "key_constant":
                scale = 1
            else:
                print('unkown method ', method)
                exit()
            float_bias_name = None
            for name in float_bias_info:
                if key.replace('_','.') in name:
                    float_bias_name = name
            if float_bias_name is not None:
                float_weight_name = float_bias_info[float_bias_name][1]
            else:
                float_weight_name = None
            return key, scale, float_bias_name, float_weight_name
    return None, None, None, None

def find_quant_init_info(model, key, atype='weight'):
    result = {}
    for init in model.graph.initializer:
        name = init.name
        print(name)
        if atype in name and key in name:
            result[name] = onnx.numpy_helper.to_array(init)
    return result

if __name__ == "__main__":
    quant_model = onnx.load('/home/c0199/PROJ/04_npu/onnx_qdq/quant.onnx')
    float_model = onnx.load('/home/c0199/PROJ/04_npu/onnx_qdq/ainr_w8f16_0d25.onnx')

    key_1d0 = {"Concat_output", "inc_0", "conv4_0", "conv3_1", "outc", "Concat_2", "up_1_Resize", "Add", "65", "67", "onnx"}
    key_0d25 = {"conv1_0", "conv1_1", "conv2_0", "conv2_1", "conv2_2", "conv2_3", "conv3_0", "Concat_1", "down", "up_Resize"}
    key_constant = { "Constant"}

    float_weight_info, float_bias_info = find_float_weight(float_model)
    quant_model = replace_zp_and_scale_first(quant_model, float_bias_info)
    quant_model = check_weight_and_replace_bias_second(quant_model, float_bias_info)
    onnx.save(quant_model, '/home/c0199/PROJ/04_npu/onnx_qdq/ainr_w8f16_0d25_qdq.onnx')
