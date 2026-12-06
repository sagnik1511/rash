# Run from the repository root with gnuplot.
set encoding utf8
set terminal svg size 720,500 font "Helvetica,13" background rgb "#f8fafc"
set samples 480
set border 3 lc rgb "#667996"
set tics nomirror textcolor rgb "#26364e"
set xlabel "Input x" textcolor rgb "#26364e"
set grid lc rgb "#d9e1ec" lw 1
set zeroaxis lc rgb "#93a3bd" lw 1
set key top left opaque textcolor rgb "#26364e" samplen 2
set style line 1 lc rgb "#3159a7" lw 3 dt 1
set style line 2 lc rgb "#ad5620" lw 3 dt 2
set style line 3 lc rgb "#42765a" lw 3 dt 4

set output "docs/diagrams/tensor-power-exp-log.svg"
set multiplot layout 2,2 rowsfirst margins 0.10,0.96,0.13,0.89 spacing 0.13,0.18
set xlabel ""
set title "Powers and square root"
set xrange [-2:4]; set yrange [-0.5:5]
plot x**2 w l ls 1 t "pow(x, 2)", (x >= 0 ? sqrt(x) : 1/0) w l ls 2 t "sqrt(x)"
set title "Exponential families"
set xrange [-2:2]; set yrange [-1:8]
plot exp(x) w l ls 1 t "exp", 2**x w l ls 2 t "exp2", (exp(x)-1) w l ls 3 t "expm1"
set xlabel "Input x"
set title "Logarithm bases"
set xrange [0.02:8]; set yrange [-4:4]
set key bottom right
plot log(x) w l ls 1 t "log", log(x)/log(2) w l ls 2 t "log2", log10(x) w l ls 3 t "log10"
set title "Shifted logarithm"
set xrange [-1:3]; set yrange [-4:2]
plot (x > -1 ? log(1+x) : 1/0) w l ls 1 t "log1p"
unset multiplot

set output "docs/diagrams/tensor-trig.svg"
set multiplot layout 2,2 rowsfirst margins 0.10,0.96,0.13,0.89 spacing 0.13,0.18
set xlabel ""
set key top left
set title "Sine and cosine (rad)"
set xrange [-pi:pi]; set yrange [-1.2:1.2]
set xtics ("−π" -pi, "0" 0, "π" pi)
plot sin(x) w l ls 1 t "sin", cos(x) w l ls 2 t "cos"
unset key
set title "Tangent branches (rad)"
set xrange [-pi:pi]; set yrange [-5:5]
plot (abs(cos(x)) > 0.10 ? tan(x) : 1/0) w l ls 1 t "tan"
set xtics autofreq
set xlabel "Input x"
set title "Inverse angles (rad)"
set xrange [-2:2]; set yrange [-1.8:3.3]
set key top right vertical font ",11" spacing 0.85
plot (abs(x) <= 1 ? asin(x) : 1/0) w l ls 1 t "asin", \
     (abs(x) <= 1 ? acos(x) : 1/0) w l ls 2 t "acos", atan(x) w l ls 3 t "atan"
set title "Hyperbolic functions"
set xrange [-2:2]; set yrange [-4:4]
set key bottom right vertical font "Helvetica,13" spacing 1
plot sinh(x) w l ls 1 t "sinh", cosh(x) w l ls 2 t "cosh"
unset multiplot

set terminal svg size 620,350 font "Helvetica,13" background rgb "#f8fafc"
set output "docs/diagrams/tensor-activations.svg"
unset title
set xrange [-4:4]; set yrange [-1.3:4.2]
set xlabel "Input x"; set ylabel "Output"
set key top left
set style line 4 lc rgb "#79458e" lw 3 dt 5
plot (x > 0 ? x : 0) w l ls 1 t "ReLU", \
     (x > 0 ? x : 0.01*x) w l ls 3 t "LeakyReLU (0.01)", \
     (1 / (1 + exp(-x))) w l ls 2 t "Sigmoid", tanh(x) w l ls 4 t "Tanh"

set output "docs/diagrams/tensor-initialization.svg"
set xrange [-3.5:5]; set yrange [-0.025:1.15]
set xlabel "Value"; set ylabel "Probability density"
set key top right
plot (x >= 0 && x <= 1 ? 1 : 0) w l ls 1 t "Uniform", \
     (exp(-x*x/2) / sqrt(2*pi)) w l ls 2 t "Normal", \
     (x > 0 ? exp(-log(x)**2/2) / (x*sqrt(2*pi)) : 1/0) w l ls 3 t "Skewed"

set output "docs/diagrams/tensor-atan2.svg"
set title "atan2(y, x)"
unset key
set size ratio -1
set xrange [-6:6]; set yrange [-4.1:4.1]
set xlabel "x"; set ylabel "y"
set xtics 2; set ytics 2
set style arrow 1 head filled size screen 0.018,18,45 lw 2 lc rgb "#3159a7"
set arrow from 0,0 to 4,3 as 1
set arrow from 0,0 to -4,3 as 1
set arrow from 0,0 to 4,-3 as 1
set arrow from 0,0 to -4,-3 as 1
set label "(4, 3)  +0.64 rad" at 3.7,3.56 center tc rgb "#182437"
set label "(−4, 3)  +2.50 rad" at -3.7,3.56 center tc rgb "#182437"
set label "(4, −3)  −0.64 rad" at 3.7,-3.56 center tc rgb "#182437"
set label "(−4, −3)  −2.50 rad" at -3.7,-3.56 center tc rgb "#182437"
plot NaN notitle
unset output
