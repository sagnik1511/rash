# Run from the repository root after executing augmentation-examples.cpp.
set encoding utf8
set terminal svg size 755,650 font "Helvetica,13" background rgb "#f1f5fb"
set output "docs/diagrams/augment-audio.svg"
set termoption noenhanced
set border 3 lc rgb "#63758e"
set tics nomirror textcolor rgb "#253750"
set grid lc rgb "#d9e2f0" lw 1
set zeroaxis lc rgb "#90a2ba"
set style line 1 lc rgb "#315cae" lw 2
set style line 2 lc rgb "#8b9bb1" lw 1.5 dt 2
set xrange [0:400]
set yrange [-1:1]
set xtics 100
set ytics 1
set multiplot layout 3,2 rowsfirst margins 0.10,0.96,0.10,0.90 spacing 0.13,0.12
set ylabel "Amplitude"
set title "Original · 8 kHz"
plot "build/augmentation/original.dat" every 4 with lines ls 1 notitle

unset ylabel
set title "Crop first, then zero-pad to 400 ms"
plot "build/augmentation/original.dat" every 4 with lines ls 2 notitle, \
     "build/augmentation/crop-pad.dat" every 4 with lines ls 1 notitle

set ylabel "Amplitude"
set title "Time shift · delay by 60 ms"
plot "build/augmentation/original.dat" every 4 with lines ls 2 notitle, \
     "build/augmentation/shift.dat" every 4 with lines ls 1 notitle

unset ylabel
set title "Resample · 8 kHz to 4 kHz (zoomed)"
set xrange [145:147]
set xtics 0.5
set yrange [0.60:0.80]
set ytics 0.1
set key top right font "Helvetica,11" spacing 0.85 samplen 1
plot "build/augmentation/original.dat" with points pt 6 ps 0.6 lc rgb "#7e8da3" title "8 kHz", \
     "build/augmentation/resample.dat" with points pt 7 ps 0.65 lc rgb "#315cae" title "4 kHz"

unset key
set xrange [0:400]
set yrange [-1:1]
set xtics 100
set ytics 1
set xlabel "Time (ms)"
set ylabel "Amplitude"
set title "Gain · half amplitude"
plot "build/augmentation/original.dat" every 4 with lines ls 2 notitle, \
     "build/augmentation/gain.dat" every 4 with lines ls 1 notitle

unset ylabel
set title "Gaussian noise · deviation 0.08"
plot "build/augmentation/noise.dat" every 4 with lines ls 1 notitle, \
     "build/augmentation/original.dat" every 4 with lines ls 2 notitle
unset multiplot
unset output
