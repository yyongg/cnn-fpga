@echo off
rem Compile and run a testbench with the Vivado simulator (xsim).
rem Usage:  hw\sim\run_sim.bat [tb_cnn_core ^| tb_cnn_axis_top]
rem Set VIVADO_BIN if Vivado is not installed in the default location.
setlocal
cd /d "%~dp0"

if "%VIVADO_BIN%"=="" set "VIVADO_BIN=C:\AMDDesignTools\2026.2\Vivado\bin"
set "TOP=%~1"
if "%TOP%"=="" set "TOP=tb_cnn_core"

set "RTL=..\rtl"
call "%VIVADO_BIN%\xvlog.bat" -sv ^
  %RTL%\cnn_pkg.sv %RTL%\cnn_cfg_pkg.sv %RTL%\ram_sdp.sv %RTL%\dot_product.sv ^
  %RTL%\threshold_unit.sv %RTL%\conv_layer.sv %RTL%\maxpool2x2.sv %RTL%\fc_layer.sv ^
  %RTL%\cnn_core.sv %RTL%\cnn_axis_top.sv ..\tb\%TOP%.sv || exit /b 1
call "%VIVADO_BIN%\xelab.bat" %TOP% -s %TOP%_snap || exit /b 1
call "%VIVADO_BIN%\xsim.bat" %TOP%_snap -R || exit /b 1
