"""Execute every code cell in order in a fresh Python process without Jupyter dependencies."""
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path

path=Path(sys.argv[1] if len(sys.argv)>1 else 'notebooks/01_EDA.ipynb')
book=json.loads(path.read_text()); namespace={'__name__':'__main__'}
for index,cell in enumerate(book['cells'],1):
    if cell['cell_type']!='code':continue
    stream=io.StringIO()
    try:
        with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            exec(compile(''.join(cell['source']),f'{path.name}:cell{index}','exec'),namespace)
    except Exception:
        print(stream.getvalue());traceback.print_exc();sys.exit(1)
    cell['execution_count']=index;cell['outputs']=[{'output_type':'stream','name':'stdout','text':stream.getvalue().splitlines(True)}]
    print(f'Cell {index}: OK')
output=path.with_name(path.stem+'_executed.ipynb');output.write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n')
print(f'Executed cleanly: {output}')
