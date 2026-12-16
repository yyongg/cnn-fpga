# Build the PYNQ-Z2 overlay: Zynq PS + AXI DMA + cnn_accel, through bitstream.
#
# Usage (from any directory):
#   vivado -mode batch -source hw/vivado/build.tcl
#
# Writes hw/pynq/cnn_accel.bit and .hwh (PYNQ needs both, same base name).
# The project goes in hw/vivado/build/. Run cnn-trainer/src/export_hw.py first
# to generate the ROM contents in hw/mem.

set here     [file normalize [file dirname [info script]]]
set hw       [file normalize $here/..]
# Set CNN_BUILD_DIR to build somewhere else (e.g. outside a synced folder).
set proj_dir [expr {[info exists ::env(CNN_BUILD_DIR)] ? [file normalize $::env(CNN_BUILD_DIR)] : "$here/build"}]
set part     xc7z020clg400-1

# Board files
proc find_pynq_board {} {
  return [lindex [get_board_parts -quiet -latest_file_version *pynq-z2*] 0]
}
set board [find_pynq_board]
if {$board eq ""} {
  puts "PYNQ-Z2 board files not installed; trying the Vivado board store..."
  catch {
    xhub::refresh_catalog [xhub::get_xstores xilinx_board_store]
    xhub::install [xhub::get_xitems -quiet *pynq-z2*]
  }
  # Vivado scans the board store only at startup, so add the new files by hand.
  set ver [version -short]
  set store_dirs {}
  foreach root [list [expr {[info exists ::env(APPDATA)] ? $::env(APPDATA) : ""}] \
                     [file join ~ .Xilinx]] {
    set d [file join $root Xilinx Vivado $ver xhub board_store xilinx_board_store XilinxBoardStore Vivado $ver boards]
    if {[file isdirectory $d]} { lappend store_dirs $d }
    set d [file join $root Vivado $ver xhub board_store xilinx_board_store XilinxBoardStore Vivado $ver boards]
    if {[file isdirectory $d]} { lappend store_dirs $d }
  }
  if {[llength $store_dirs]} {
    set_param board.repoPaths [concat [get_param board.repoPaths] $store_dirs]
  }
  set board [find_pynq_board]
}
if {$board eq ""} {
  error "PYNQ-Z2 board files not found. Install them in Vivado (Tools > Vivado Store > Boards > PYNQ-Z2), or just rerun this script if it reported installing them."
}

# Project
create_project cnn_accel $proj_dir -part $part -force
set_property board_part $board [current_project]

add_files -norecurse [glob $hw/rtl/*.sv] $hw/rtl/cnn_accel.v
# $readmemh finds the ROM files by name, so they must be project sources.
add_files -norecurse [glob $hw/mem/*.mem]
update_compile_order -fileset sources_1

# Block design
create_bd_design system

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
  -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps
set_property -dict [list \
  CONFIG.PCW_USE_S_AXI_HP0 {1} \
  CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
] $ps

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma]
set_property -dict [list \
  CONFIG.c_include_sg {0} \
  CONFIG.c_sg_include_stscntrl_strm {0} \
  CONFIG.c_m_axis_mm2s_tdata_width {8} \
  CONFIG.c_s_axis_s2mm_tdata_width {32} \
] $dma

create_bd_cell -type module -reference cnn_accel cnn

connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins cnn/s_axis]
connect_bd_intf_net [get_bd_intf_pins cnn/m_axis]      [get_bd_intf_pins dma/S_AXIS_S2MM]

# PS -> DMA control registers (AXI-Lite on GP0)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {
  Clk_master {/ps7/FCLK_CLK0} Clk_slave {Auto} Clk_xbar {Auto}
  Master {/ps7/M_AXI_GP0} Slave {/dma/S_AXI_LITE} intc_ip {New AXI Interconnect} master_apm {0}
} [get_bd_intf_pins dma/S_AXI_LITE]

# DMA -> DDR through HP0 (both directions)
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {
  Clk_master {/ps7/FCLK_CLK0} Clk_slave {/ps7/FCLK_CLK0} Clk_xbar {/ps7/FCLK_CLK0}
  Master {/dma/M_AXI_MM2S} Slave {/ps7/S_AXI_HP0} intc_ip {Auto} master_apm {0}
} [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {
  Clk_master {/ps7/FCLK_CLK0} Clk_slave {/ps7/FCLK_CLK0} Clk_xbar {/ps7/FCLK_CLK0}
  Master {/dma/M_AXI_S2MM} Slave {/ps7/S_AXI_HP0} intc_ip {Auto} master_apm {0}
} [get_bd_intf_pins dma/M_AXI_S2MM]

# Accelerator clock and reset: same 100 MHz clock as the DMA
set rst [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins cnn/aclk]
connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins cnn/aresetn]

assign_bd_address
validate_bd_design
save_bd_design

set bd_file [get_files system.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join [file dirname $bd_file] hdl system_wrapper.v]
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Implementation
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
  error "Implementation failed; see $proj_dir/cnn_accel.runs/impl_1/runme.log"
}
open_run impl_1
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "Worst setup slack: $wns ns"
if {$wns < 0} { puts "WARNING: timing not met at 100 MHz" }
report_utilization -file $proj_dir/utilization.rpt

# Outputs for PYNQ
set out_dir $hw/pynq
file mkdir $out_dir
file copy -force [glob $proj_dir/cnn_accel.runs/impl_1/*.bit] $out_dir/cnn_accel.bit
file copy -force [glob $proj_dir/cnn_accel.gen/sources_1/bd/system/hw_handoff/system.hwh] $out_dir/cnn_accel.hwh
puts "Wrote $out_dir/cnn_accel.bit and cnn_accel.hwh"
