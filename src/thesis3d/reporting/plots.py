"""Scientific figures from saved final metrics. No research stages are invoked."""
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

LABELS={'smoke':'SMOKE','imvoxelnet':'ImVoxelNet'}
COLORS={'smoke':'#4472C4','imvoxelnet':'#C55A11'}


@dataclass
class Style:
    axis_label:int=15
    tick_label:int=13
    legend:int=12
    title:int=14
    value_label:int=11
    dpi:int=240


def finish(fig, axes, destination, style):
    for axis in np.asarray(axes,dtype=object).ravel():
        axis.tick_params(labelsize=style.tick_label)
        axis.xaxis.label.set_size(style.axis_label);axis.yaxis.label.set_size(style.axis_label)
        axis.title.set_size(style.title);axis.grid(alpha=.25,axis='y');axis.set_axisbelow(True)
        handles,labels=axis.get_legend_handles_labels()
        if handles:axis.legend(fontsize=style.legend)
    fig.tight_layout()
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=style.dpi,bbox_inches='tight')
    return fig


def value(results,model,variant,metric='3D',group='adaptation'):
    data=results.dair(group=group,model=model,class_name='Car')
    row=data[data.variant==variant]
    if len(row)!=1:raise ValueError((model,variant,group,len(row)))
    return float(row[f'{metric}_AP40_moderate_strict'].iloc[0])


def adaptation_figures(results, output, style=None):
    style=style or Style();output=Path(output);figures=[]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4))
    for axis,metric in zip(axes,['BEV','3D']):
        for model in LABELS:
            axis.plot(range(5),[value(results,model,f'finetune_full_{p:03d}pct',metric) for p in (1,5,10,25,100)],
                      marker='o',color=COLORS[model],label=LABELS[model])
        axis.set_xticks(range(5),['1%','5%','10%','25%','100%'])
        axis.set_xlabel('Udział danych treningowych');axis.set_ylabel(f'{metric} AP40, moderate, strict')
    figures.append(finish(fig,axes,output/'fraction_sweep_car.jpg',style))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6))
    for axis,metric in zip(axes,['BEV','3D']):
        for offset,variant,label in [(-.18,'finetune_full_100pct','Checkpoint KITTI'),(.18,'scratch_control_100pct','Losowa inicjalizacja')]:
            axis.bar(np.arange(2)+offset,[value(results,m,variant,metric) for m in LABELS],width=.36,label=label)
        axis.set_xticks([0,1],list(LABELS.values()));axis.set_ylabel(f'{metric} AP40, moderate, strict')
    figures.append(finish(fig,axes,output/'initialization_control_car.jpg',style))
    fig,axis=plt.subplots(figsize=(8.4,4.6))
    for offset,variant,label in [(-.18,'finetune_partial_100pct','Częściowe'),(.18,'finetune_full_100pct','Pełne')]:
        axis.bar(np.arange(2)+offset,[value(results,'imvoxelnet',variant,k) for k in ['BEV','3D']],width=.36,label=label)
    axis.set_xticks([0,1],['BEV AP40','3D AP40']);axis.set_ylabel('AP40, moderate, strict')
    figures.append(finish(fig,[axis],output/'imvoxelnet_partial_vs_full.jpg',style))
    return figures


def minority_figure(results, output, style=None):
    style = style or Style()
    data = results.table('minority/coverage_by_image_height.csv')
    bins = ['25-39 px', '40-79 px', '>=80 px']
    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    for offset, name, label in [(-.18, 'Pedestrian', 'Piesi'), (.18, 'Cyclist', 'Rowerzyści')]:
        values = data[data['class'] == name].set_index('bin').loc[bins, 'gt_coverage_percent']
        bars = axis.bar(np.arange(3) + offset, values, width=.36, label=label)
        axis.bar_label(bars, fmt='%.1f', padding=2, fontsize=style.value_label)
    axis.set_xticks(range(3), bins)
    axis.set_ylim(0, 110)
    axis.set_xlabel('Wysokość prostokąta referencyjnego')
    axis.set_ylabel('Dopasowane adnotacje [%]')
    return finish(fig, [axis], Path(output)/'smoke_minority_coverage_by_height.jpg', style)


def geometry_figures(results,output,style=None):
    style=style or Style();output=Path(output);figures=[]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4))
    focal=[(.95,'0p95'),(.98,'0p98'),(.99,'0p99'),(1.01,'1p01'),(1.02,'1p02'),(1.05,'1p05')]
    pitch=[(-2,'m02'),(-.5,'m0p5'),(-.25,'m0p25'),(.25,'p0p25'),(.5,'p0p5'),(2,'p02')]
    for model in LABELS:
        baseline=value(results,model,'finetune_full_100pct')
        for axis,points,kind,neutral in [(axes[0],focal,'focal',1.),(axes[1],pitch,'pitch',0.)]:
            pairs=sorted([(x,value(results,model,f'g2_{kind}_{token}',group='calibration')) for x,token in points]+[(neutral,baseline)])
            axis.plot(*zip(*pairs),marker='o',color=COLORS[model],label=LABELS[model])
    axes[0].set_xlabel('Skala ogniskowej');axes[1].set_xlabel('Błąd pochylenia [°]')
    axes[0].set_ylabel('3D AP40, moderate, strict');axes[0].set_xlim(.95,1.05);axes[1].set_xlim(-2,2)
    axes[0].set_xticks([.95,.98,1.,1.02,1.05]);axes[1].set_xticks([-2,-1,0,1,2])
    figures.append(finish(fig,axes,output/'calibration_sensitivity_car_3d_ap40.jpg',style))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6))
    for model,axis in zip(LABELS,axes):
        for prefix,label in [('g3b_free_ray','Wzdłuż promienia'),('g3c_free_vertical','Pionowo')]:
            values=[value(results,model,'finetune_full_100pct')]+[value(results,model,f'{prefix}_a{a:03d}',group='ground_refined') for a in (25,50,75,100)]
            axis.plot([0,.25,.5,.75,1],values,marker='o',label=label)
        axis.set_title(LABELS[model]);axis.set_xlabel('Współczynnik korekcji α')
    axes[0].set_ylabel('3D AP40, moderate, strict')
    figures.append(finish(fig,axes,output/'g3_correction_strength_car_3d_ap40.jpg',style))
    data=results.table('geometry/imvoxelnet_range_by_distance.csv')
    pivot=data.pivot(index='distance_bin',columns='subset',values='inside_percent').reindex(['0-30','30-50','50-70','70-100','>=100'])
    fig,axis=plt.subplots(figsize=(8.2,4.6))
    for shift,subset,label in [(-.18,'all','Wszystkie'),(.18,'moderate','Moderate')]:
        bars=axis.bar(np.arange(len(pivot))+shift,pivot[subset],width=.36,label=label)
        axis.bar_label(bars,fmt='%.1f',padding=2,fontsize=style.value_label)
    axis.set_xticks(np.arange(len(pivot)),pivot.index);axis.set_ylim(0,110)
    axis.set_xlabel('Odległość pozioma środka dolnej podstawy [m]');axis.set_ylabel('Obiekty w nominalnym zakresie [%]')
    figures.append(finish(fig,[axis],output/'imvoxelnet_range_by_distance.jpg',style))
    return figures


def temporal_figures(results,output,style=None):
    style=style or Style();output=Path(output);figures=[]
    data=results.table('temporal/ap_comparison.csv')
    data=data[(data.scope=='full')&data.variant.isin(['T0','ST'])]
    groups=[('smoke','Car'),('imvoxelnet','Car'),('smoke','Pedestrian')]
    fig,axis=plt.subplots(figsize=(9,4.6))
    for shift,variant,label in [(-.18,'T0','Bez śledzenia'),(.18,'ST','SimpleTrack')]:
        vals=[float(data[(data.model==m)&(data['class']==c)&(data.variant==variant)]['3D_AP40_moderate_strict'].iloc[0]) for m,c in groups]
        bars=axis.bar(np.arange(3)+shift,vals,width=.36,label=label)
        axis.bar_label(bars,fmt='%.4f',padding=2,fontsize=style.value_label)
    axis.set_xticks(range(3),[f'{LABELS[m]}\n{c}' for m,c in groups]);axis.set_ylabel('3D AP40, moderate, strict')
    figures.append(finish(fig,[axis],output/'simpletrack_final_ap.jpg',style))
    data = results.table('temporal/si_comparison.csv')
    groups = list(data[data.variant == 'T0'][['model', 'class']].itertuples(index=False, name=None))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    for axis, metric, title in zip(axes, ['SI_percent', 'evaluated_pair_percent'],
            ['Stability Index [0–100]', 'Pary uwzględnione w SI / pary GT [%]']):
        for shift, variant, label in [(-.18, 'T0', 'Bez śledzenia'), (.18, 'ST', 'SimpleTrack')]:
            values = [float(data[(data.model == m) & (data['class'] == c) &
                                (data.variant == variant)][metric].iloc[0]) for m, c in groups]
            bars = axis.bar(np.arange(len(groups)) + shift, values, width=.36, label=label)
            axis.bar_label(bars, fmt='%.1f', padding=2, fontsize=style.value_label)
        axis.set_ylim(0, 112)
        axis.set_xticks(range(len(groups)), [f'{LABELS[m]}\n{c}' for m, c in groups])
        axis.set_ylabel(title)
    figures.append(finish(fig, axes, output/'simpletrack_si.jpg', style))
    return figures
