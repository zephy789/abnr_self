import onnx
import numpy as np

def replace_zp_and_scale(model, replace_dict):
    for init in model.graph.initializer:
        name = init.name
        if name in replace_dict:
            value = replace_dict[name]
            init.CopyFrom(onnx.numpy_helper.from_array(value, name=name))
    return model

if __name__ == "__main__":
    onnx_path = "/home/c0199/PROJ/04_npu/npu_toolchain/linux/samples/ainr_0105/convert_model/ainr_w8f16_0d25_quant.onnx"
    model = onnx.load(onnx_path)
    key_sp = {"65", "67", "onnx"}
    key_1d0 = {"Concat_output", "inc_0", "conv4_0", "conv3_1", "outc", "Concat_2", "up_1_Resize", "Add", "Constant", "65", "67"}
    key_0d25 = {"conv1", "conv2", "conv3_0", "Concat_0", "Concat_1", "down", "up_Resize"}

    replace_dict = {}
    for init in model.graph.initializer: 
        if 'scale' in init.name:
            if 'output' in init.name:
                if any(key in init.name and key for key in key_1d0):
                    scale = (1 - 0) / 65535
                    replace_dict[init.name] = np.array(scale, dtype=np.float32)
                elif any(key in init.name and key for key in key_0d25):
                    scale = (0.25 - 0) / 65535
                    replace_dict[init.name] = np.array(scale, dtype=np.float32)
                else:
                    print("other:")
                    print(init.name)
            elif 'bias' in init.name:
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            elif 'weight' in init.name:
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            elif any(key in init.name and key for key in key_sp):
                scale = (1 - 0) / 65535
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            else:
                print("other:")
                print(init.name)
        elif 'zero_point' in init.name:
            if 'output' in init.name:
                if any(key in init.name and key for key in key_1d0):
                    replace_dict[init.name] = np.array(1, dtype=np.float32)
                elif any(key in init.name and key for key in key_0d25):
                    replace_dict[init.name] = np.array(1, dtype=np.float32)
                else:
                    print("other:")
                    print(init.name)
            elif 'bias' in init.name:
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            elif 'weight' in init.name:
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            elif any(key in init.name and key for key in key_sp):
                replace_dict[init.name] = np.array(1, dtype=np.float32)
            else:
                print("other:")
                print(init.name)
    print(replace_dict)
    new_model = replace_zp_and_scale(model, replace_dict)
    onnx.save(new_model, 'quant_change.onnx')
