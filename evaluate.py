import json
from pathlib import Path
from model import generate,fit,evaluate

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    train,y=generate();test,truth=generate(300,10029);model=fit(train,y)
    summary,audit,diagnostic=evaluate(model,test,truth)
    train.join(y).to_csv(out/'training_points.csv',index_label='point_id',float_format='%.10f')
    audit.to_csv(out/'test_audit.csv',index_label='point_id',float_format='%.10f')
    summary.to_csv(out/'summary.csv',index=False,float_format='%.10f')
    result={'training_points':500,'test_points':300,'fourier_features':128,'gamma':1.,**diagnostic,'results':summary.to_dict('records')}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
