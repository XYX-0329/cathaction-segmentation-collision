"""First outer fold only. Evaluate existing predictions on its two development groups."""
from pathlib import Path
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parents[1]
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text())

def check(ok, path):
    if not ok:
        raise ValueError(str(path))

def evaluate():
    names = {'v2': 'U-Net + Transformer', 'segformer': 'SegFormer-B0'}
    configs, results = [], {}
    for model in names:
        folder = root / model / 'runs/fold_1'
        spec = read(folder / 'manifest.json')
        config = spec['config']
        check(spec['held']==1 and spec['dev']==[2,3] and
              config['initial_steps']==800 and config['threshold']==0.5, folder)
        configs.append({k: config[k] for k in ('seed','patch','batch','image','patch_sampling',
                      'archive_sha256','threshold','loss','initial_steps','learning_rate')})
        check(configs[0]==configs[-1], folder)
        results[model] = {}
        for k, n in [(2,1327),(3,862)]:
            path = folder / f'oof_{k}.npy'
            meta = read(path.with_suffix('.json'))
            check(meta['signature']==spec['sign'] and meta['train']==[5-k] and meta['target']==k
                  and meta['source']==sha(folder / f'inner_for_{k}.pt') and meta['digest']==sha(path),path)
            prob = np.load(path, mmap_mode='r', allow_pickle=False)
            cache = np.load(root / f'data/cache/g{k}.npy', mmap_mode='r', allow_pickle=False)
            check(prob.shape==(n,512,512) and cache.shape==(n,2,512,512),path)
            rows = []
            for p, y in zip(prob, cache[:,1], strict=True):
                check(0<=p.min() and p.max()<=1,path)
                pred, truth = p>=0.5, y>0
                tp, pos, fg = map(np.count_nonzero,(pred & truth,pred,truth))
                rows.append((tp,pos,fg,2*tp/(pos+fg) if pos+fg else 1.))
            results[model][k] = np.array(rows)
    lines = ['# Task 1 基础模型内部对照','',
        '仅用第一外折的两个开发组。第 3 组训练后预测第 2 组，反向同理。两个方向分别训练 800 步，阈值均为 0.50。未读取第 1 组或比赛测试数据。已核验训练分组、断点与概率文件的 SHA-256 及配对帧数。',
        '', '| 模型 | 训练 → 验证 | 帧数 | 逐帧 Dice | 标注非空 Dice | 像素精确率 | 像素召回率 | 空预测帧数 | 误检像素 | 漏检像素 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for model, label in names.items():
        for k, data in results[model].items():
            tp,pos,fg,dice = data.T
            a,b,c = map(lambda x:int(x.sum()),(tp,pos,fg))
            prec = f'{a/b:.2%}' if b else '未定义'
            lines.append(f'| {label} | {5-k} → {k} | {len(tp)} | {dice.mean():.4f} | {dice[fg>0].mean():.4f} | {prec} | {a/c:.2%} | {(pos==0).sum()} | {b-a} | {c-a} |')
    lines.append('')
    avgs = {}
    for model, label in names.items():
        avgs[model] = np.mean([v[:,3].mean() for v in results[model].values()])
        lines.append(f'- {label} 两组等权 Dice 为 {avgs[model]:.4f}。')
    for k in (2,3):
        check(np.array_equal(results['v2'][k][:,2],results['segformer'][k][:,2]),k)
    lines += [f"- SegFormer-B0 减去混合模型的两组等权差值为 {avgs['segformer']-avgs['v2']:+.4f}。",'',
        '预测和标注同时为空时 Dice 计 1，只有一方为空计 0。精确率和召回率按组汇总像素。相邻帧相关，前缀组与患者的对应关系未经确认。结果只用于基础模型诊断，不能当作三折正式成绩，也不能据此判断双模型效果。','',
        '在 CATHACTION 根目录运行 `.venv/bin/python diagnostics/compare_bases.py` 可复算。']
    report = '\n'.join(lines)+'\n'
    print(report)
    Path(__file__).with_name('基础模型内部对照.md').write_text(report,encoding='utf-8')

if __name__ == '__main__':
    evaluate()
