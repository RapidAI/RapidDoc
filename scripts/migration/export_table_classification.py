"""冻结当前 Paddle 表格分类前处理、解码与真实 CPU 模型输出。"""
import cv2
import numpy as np
import onnxruntime as ort
from rapid_doc.model.table.rapid_table_self.table_cls.main import PaddleCls
from rapid_doc.model.table.rapid_table_self.inference_engine.onnxruntime.optimization import classifier_output_type
from common import ROOT,write_json,digest

def main():
    processor=PaddleCls.__new__(PaddleCls)
    processor.inp_h=processor.inp_w=224;processor.resize_short=256
    processor.mean=np.array([.485,.456,.406],np.float32)
    processor.std=np.array([.229,.224,.225],np.float32)
    output=ROOT/'build/migration/table-classification';output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(7842);cases=[]
    for height,width in [(1,1),(1,10),(3,5),(4,8),(43,77),(77,43),(224,224),(256,256),(256,320),(320,480),(1024,768),(32,1000),(319,479)]:
        image=rng.integers(0,256,(height,width,3),dtype=np.uint8)
        tensor=processor.batch_preprocess([image])
        name=f'{width}x{height}';source=output/f'{name}.bgr';expected=output/f'{name}.f32'
        source.write_bytes(image.tobytes());expected.write_bytes(tensor.astype('<f4',copy=False).tobytes())
        cases.append(dict(id=name,width=width,height=height,bgr_file=source.relative_to(ROOT).as_posix(),tensor_file=expected.relative_to(ROOT).as_posix(),sha256=digest(expected.read_bytes())))
    model=ROOT/'rapid_doc/model/table/rapid_table_self/models/paddle_cls.onnx'
    output_type=classifier_output_type(model)
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    processor.session=lambda x:session.run(None,{session.get_inputs()[0].name:x})
    processor.output_type=output_type;processor.cls={0:'wired',1:'wireless'}
    images=[]
    for name in ['wired','wireless','blank']:
        path=ROOT/f'build/migration/table-images/{name}.png';image=cv2.imread(str(path))
        tensor=processor.batch_preprocess([image]);labels,scores=processor.predict_with_scores(tensor)
        images.append(dict(input=str(path),label=labels[0],score=scores[0]))
    decode=[]
    for kind,values in [('probabilities',[.9,.1]),('probabilities',[.5,.5]),('probabilities',[0.,1.]),('logits',[2000.,1999.]),('logits',[-1000.,1000.]),('logits',[-1.,-1.])]:
        processor.output_type=kind;processor.session=lambda x,v=values:[np.array([v],np.float32)]
        labels,scores=processor.predict_with_scores(None)
        decode.append(dict(output_type=kind,values=values,label=labels[0],score=scores[0]))
    write_json(ROOT/'build/migration/table-classification.json',dict(cases=cases,images=images,decode=decode,model=model.relative_to(ROOT).as_posix(),sha256=digest(model.read_bytes()),output_type=output_type,opencv=cv2.__version__))
    print(f'Exported {len(cases)} Paddle tensors, {len(decode)} decoder cases and {len(images)} classifications')
if __name__=='__main__':main()
