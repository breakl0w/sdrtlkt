#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: UHF GFSK Mic TX
# Description: UHF GFSK Digital Wireless Mic - Transmitter (PlutoSDR)
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
from gnuradio import audio
from gnuradio import blocks
from gnuradio import digital
from gnuradio import filter
from gnuradio.filter import firdes
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from gnuradio import iio
import sip
import threading



class uhf_mic_tx(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "UHF GFSK Mic TX", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("UHF GFSK Mic TX")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except BaseException as exc:
            print(f"Qt GUI: Could not set Icon: {str(exc)}", file=sys.stderr)
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "uhf_mic_tx")

        try:
            geometry = self.settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
        except BaseException as exc:
            print(f"Qt GUI: Could not restore geometry: {str(exc)}", file=sys.stderr)
        self.flowgraph_started = threading.Event()

        ##################################################
        # Variables
        ##################################################
        self.tx_freq = tx_freq = 500000000
        self.tx_atten = tx_atten = 30
        self.samp_rate = samp_rate = 1024000
        self.gfsk_sps = gfsk_sps = 16
        self.gfsk_sensitivity = gfsk_sensitivity = 0.09817477042468103
        self.gfsk_bt = gfsk_bt = 0.35
        self.audio_rate = audio_rate = 8000

        ##################################################
        # Blocks
        ##################################################

        self._tx_freq_range = qtgui.Range(470000000, 698000000, 100000, 500000000, 200)
        self._tx_freq_win = qtgui.RangeWidget(self._tx_freq_range, self.set_tx_freq, "TX Frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_grid_layout.addWidget(self._tx_freq_win, 0, 0, 1, 2)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self._tx_atten_range = qtgui.Range(0, 89, 1, 30, 200)
        self._tx_atten_win = qtgui.RangeWidget(self._tx_atten_range, self.set_tx_atten, "TX Attenuation (dB)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_grid_layout.addWidget(self._tx_atten_win, 1, 0, 1, 2)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.unpack_bits = blocks.unpack_k_bits_bb(8)
        self.resampler_down = filter.rational_resampler_fff(
                interpolation=1,
                decimation=6,
                taps=[],
                fractional_bw=0)
        self.pluto_sink = iio.fmcomms2_sink_fc32('ip:192.168.10' if 'ip:192.168.10' else iio.get_pluto_uri(), [True, True], 32768, False)
        self.pluto_sink.set_len_tag_key('')
        self.pluto_sink.set_bandwidth(200000)
        self.pluto_sink.set_frequency(tx_freq)
        self.pluto_sink.set_samplerate(samp_rate)
        self.pluto_sink.set_attenuation(0, tx_atten)
        self.pluto_sink.set_filter_params('Auto', '', 0, 0)
        self.gfsk_mod = digital.gfsk_mod(
            samples_per_symbol=gfsk_sps,
            sensitivity=gfsk_sensitivity,
            bt=gfsk_bt,
            verbose=False,
            log=False,
            do_unpack=True)
        self.freq_display = qtgui.freq_sink_c(
            2048, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            tx_freq, #fc
            samp_rate, #bw
            "TX Spectrum", #name
            1,
            None # parent
        )
        self.freq_display.set_update_time(0.10)
        self.freq_display.set_y_axis((-140), 10)
        self.freq_display.set_y_label('Relative Gain', 'dB')
        self.freq_display.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.freq_display.enable_autoscale(False)
        self.freq_display.enable_grid(True)
        self.freq_display.set_fft_average(1.0)
        self.freq_display.enable_axis_labels(True)
        self.freq_display.enable_control_panel(False)
        self.freq_display.set_fft_window_normalized(False)



        labels = ['TX', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.freq_display.set_line_label(i, "Data {0}".format(i))
            else:
                self.freq_display.set_line_label(i, labels[i])
            self.freq_display.set_line_width(i, widths[i])
            self.freq_display.set_line_color(i, colors[i])
            self.freq_display.set_line_alpha(i, alphas[i])

        self._freq_display_win = sip.wrapinstance(self.freq_display.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._freq_display_win, 2, 0, 4, 4)
        for r in range(2, 6):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 4):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.float_to_char = blocks.float_to_char(1, 127)
        self.audio_src = audio.source(48000, '', True)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.audio_src, 0), (self.resampler_down, 0))
        self.connect((self.float_to_char, 0), (self.unpack_bits, 0))
        self.connect((self.gfsk_mod, 0), (self.freq_display, 0))
        self.connect((self.gfsk_mod, 0), (self.pluto_sink, 0))
        self.connect((self.resampler_down, 0), (self.float_to_char, 0))
        self.connect((self.unpack_bits, 0), (self.gfsk_mod, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "uhf_mic_tx")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_tx_freq(self):
        return self.tx_freq

    def set_tx_freq(self, tx_freq):
        self.tx_freq = tx_freq
        self.freq_display.set_frequency_range(self.tx_freq, self.samp_rate)
        self.pluto_sink.set_frequency(self.tx_freq)

    def get_tx_atten(self):
        return self.tx_atten

    def set_tx_atten(self, tx_atten):
        self.tx_atten = tx_atten
        self.pluto_sink.set_attenuation(0,self.tx_atten)

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.freq_display.set_frequency_range(self.tx_freq, self.samp_rate)
        self.pluto_sink.set_samplerate(self.samp_rate)

    def get_gfsk_sps(self):
        return self.gfsk_sps

    def set_gfsk_sps(self, gfsk_sps):
        self.gfsk_sps = gfsk_sps

    def get_gfsk_sensitivity(self):
        return self.gfsk_sensitivity

    def set_gfsk_sensitivity(self, gfsk_sensitivity):
        self.gfsk_sensitivity = gfsk_sensitivity

    def get_gfsk_bt(self):
        return self.gfsk_bt

    def set_gfsk_bt(self, gfsk_bt):
        self.gfsk_bt = gfsk_bt

    def get_audio_rate(self):
        return self.audio_rate

    def set_audio_rate(self, audio_rate):
        self.audio_rate = audio_rate




def main(top_block_cls=uhf_mic_tx, options=None):

    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    tb.start()
    tb.flowgraph_started.set()

    tb.show()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    qapp.exec_()

if __name__ == '__main__':
    main()
