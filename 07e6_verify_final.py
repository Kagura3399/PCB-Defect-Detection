"""Run the 07e3 similarity screening on the final allocation."""
from pathlib import Path
import runpy
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    mod=runpy.run_path(str(ROOT/'07e3_verify_dataset.py'))
    main=mod['main']
    main.__globals__.update(DATA=ROOT/'dataset_final', INDEX=ROOT/'results/Dataset_Final/image_index_final.csv', OUT=ROOT/'results/Dataset_Verification_Final')
    main()
    print('Note: inherited filenames may say v3; this scan uses dataset_final. Review residual candidates before training.')
